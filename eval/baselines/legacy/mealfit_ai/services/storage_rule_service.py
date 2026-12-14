"""출처와 조건을 확인한 보관 권장 기간만 조회함."""
import json
import math
import calendar
from datetime import date, timedelta
from pathlib import Path
from mealfit_ai.errors import ServiceError

DISCLAIMER = '식재료와 보관 조건을 기준으로 산정한 권장 보관 날짜입니다. 실제 제품의 소비기한이나 식품의 안전성을 보장하지 않습니다.'


# 실행 시 작은 기준표만 읽으며 ML 모델·외부 API를 사용하지 않음.
class StorageRuleService:
    # 버전과 표준 ID의 유일성을 검사하고 기준표를 재사용함.
    def __init__(self, config):
        self.config=config
        table=json.loads(Path(__file__).with_name('storage_rules.json').read_text(encoding='utf-8'))
        self.table=table
        self.entries={row['ingredientId']:row for row in table['ingredients']}
        if len(self.entries)!=59 or len(table['ingredients'])!=59:
            raise ValueError('59개 표준 재료 기준표 검증 실패')
        for entry in self.entries.values():
            for rule in entry['rules']:
                if not (type(rule['durationMin']) is int and type(rule['durationMax']) is int
                        and 0<rule['durationMin']<=rule['durationMax'] and rule['sourceIds']
                        and rule['durationUnit'] in ('Days','Weeks','Months','Years')
                        and all(key in table['sources'] for key in rule['sourceIds'])):
                    raise ValueError('근거 없는 기간 또는 잘못된 규칙')

    # 날짜 계산과 근거별 안내를 구분해59종 전체 처리 현황을 반환함.
    def coverage(self):
        return dict(referenceVersion=self.table['referenceVersion'],counts=self.table['counts'],ingredients=[dict(
            ingredientId=e['ingredientId'],ingredientName=e['ingredientName'],status=e['status'],
            reason=e['review']['reason'],guidanceType=e['guidance']['type'],
            supportedConditions=[dict(storageLocation=r['storageLocation'],foodState=r['foodState'],
                isOpened=r['isOpened'],stateLabel=r['stateLabel'],durationMin=r['durationMin'],
                durationMax=r['durationMax'],durationUnit=r['durationUnit']) for r in e['rules']]) for e in self.entries.values()])

    # 자료 부족과 조건 불명확을 임의 날짜 없이 수동 입력 상태로 반환함.
    def unavailable(self, reason, message, entry=None):
        guidance=entry['guidance'] if entry else {}
        return dict(predictable=False,source='RULE_BASED',referenceVersion=self.table['referenceVersion'],
            requiresConfirmation=True,reasonCode=reason,message=guidance.get('message',message),
            guidanceType=guidance.get('type','MANUAL_INPUT'),conditions=guidance.get('conditions',[]),
            sourceReferences=[self.table['sources'][key] for key in guidance.get('sourceIds',[])],limitations=[DISCLAIMER])

    # 월·년은 고정 일수로 바꾸지 않고 원문 단위에 따라 달력의 말일을 보정함.
    @staticmethod
    def period_dates(rule, stocked):
        # 해당 달에 없는 날짜는 말일로 계산함.
        def advance(value):
            unit=rule['durationUnit']
            if unit in ('Days','Weeks'):
                return stocked+timedelta(days=value*(7 if unit=='Weeks' else 1))
            months=value*(12 if unit=='Years' else 1)
            total=stocked.year*12+stocked.month-1+months
            year,month=divmod(total,12); month+=1
            return date(year,month,min(stocked.day,calendar.monthrange(year,month)[1]))
        return advance(rule['durationMin']),advance(rule['durationMax'])

    # 기준표의 상태·온도·기준 시점에서만 주의사항을 생성함.
    @staticmethod
    def rule_conditions(rule):
        storage=rule['storageLocation']
        location={'FRIDGE':'냉장0~4°C 보관 기준','FREEZER':'-18°C 이하 냉동 보관 기준',
                  'PANTRY':'서늘하고 건조한 실온 보관 기준'}[storage]
        return list(dict.fromkeys([rule['stateLabel']+' 기준',location,rule['anchorCondition'],
            *rule['conditions'],'개봉 또는 보관 조건 변경 시 날짜가 달라질 수 있음',
            '위 기준과 실제 보관 상태가 다르거나 확인하기 어려우면 직접 입력']))

    # 신규 입고의 기준 조건을 안내하며 실제 상태를 확인한 것처럼 간주하지 않음.
    def preview_stock_in(self, body):
        if not self.config.get('EXPIRY_RULES_ENABLED',True):
            raise ServiceError(503,'EXPIRY_003','보관 기간 추정이 꺼져 있습니다. 직접 입력해 주세요.')
        identifier=body.get('ingredientId')
        entry=self.entries.get(identifier) if type(identifier) is int else None
        if not entry or entry['ingredientName']!=body.get('ingredientName'):
            return self.unavailable('UNSUPPORTED_INGREDIENT','권장 보관 정보가 없어 소비기한을 직접 입력해 주세요.')
        try:
            stocked=date.fromisoformat(body['stockedOn'])
            as_of=date.fromisoformat(body['asOfDate'])
            if stocked>as_of:
                raise ValueError()
        except (ValueError,KeyError,TypeError) as error:
            raise ServiceError(422,'EXPIRY_001','실제 입고일을 확인해 주세요.') from error
        rules=[r for r in entry['rules'] if r['storageLocation']==body.get('storageLocation')]
        if len(rules)!=1:
            return self.unavailable('NO_REFERENCE_RULE','권장 보관 정보가 없어 소비기한을 직접 입력해 주세요.',entry)
        rule=rules[0]
        conditions=self.rule_conditions(rule)
        suggested,maximum=self.period_dates(rule,stocked)
        return dict(predictable=True,source='RULE_BASED',referenceVersion=self.table['referenceVersion'],
            ingredientId=identifier,ingredientName=entry['ingredientName'],ruleId=rule['ruleId'],
            recommendedMinDays=(suggested-stocked).days,recommendedMaxDays=(maximum-stocked).days,
            recommendedDate=suggested.isoformat(),periodAnchor=rule['periodAnchor'],
            sourceReferences=[self.table['sources'][key] for key in rule['sourceIds']],
            conditions=conditions,limitations=[DISCLAIMER,*rule['limitations']],requiresConfirmation=True,
            recommendationPast=suggested<as_of,guidanceType='DURATION')

    # 입고일에서 경과 기간을 초기화하지 않고 출처 범위의 짧은 기간을 적용함.
    def predict(self, body):
        if not self.config.get('EXPIRY_RULES_ENABLED',True):
            raise ServiceError(503,'EXPIRY_003','보관 기간 추정이 꺼져 있습니다. 직접 입력해 주세요.')
        if not isinstance(body,dict):
            raise ServiceError(400,'EXPIRY_001','JSON 객체를 입력해 주세요.')
        if body.get('hasUserExpiry') is True:
            return self.unavailable('USER_EXPIRY_EXISTS','제품에 표시된 기한 또는 직접 입력한 기한을 우선합니다.')
        identifier=body.get('ingredientId')
        entry=self.entries.get(identifier) if type(identifier) is int else None
        if not entry or entry['ingredientName']!=body.get('ingredientName'):
            return self.unavailable('UNSUPPORTED_INGREDIENT','DB 표준 식재료와 일치하지 않습니다. 직접 입력해 주세요.')
        try:
            stocked=date.fromisoformat(body['stockedOn'])
            as_of=date.fromisoformat(body['asOfDate'])
            opened_on=date.fromisoformat(body['openedDate']) if body.get('openedDate') else None
            if stocked>as_of or type(body.get('isOpened')) is not bool:
                raise ValueError('입고일·개봉 여부 확인 필요')
            if body['isOpened'] and (not opened_on or not stocked<=opened_on<=as_of):
                raise ValueError('개봉일 확인 필요')
            if not body['isOpened'] and opened_on:
                raise ValueError('미개봉 상태에 개봉일이 있음')
        except (ValueError,KeyError,TypeError) as error:
            raise ServiceError(422,'EXPIRY_001','실제 입고일·개봉 상태·날짜를 확인해 주세요.') from error
        if not entry['rules']:
            return self.unavailable('NO_REFERENCE_RULE',entry['review']['reason'],entry)
        if body.get('hasComplexStorageHistory') is not False:
            return self.unavailable('COMPLEX_HISTORY','보관 조건이 변경된 경우의 복합 규칙이 없어 직접 입력이 필요합니다.')
        if body.get('continuousStorageConfirmed') is not True or body.get('storageStartConfirmed') is not True:
            return self.unavailable('UNCONFIRMED_CONTEXT','구입 후 즉시 냉장과 입고일·보관 시작일 일치를 확인해 주세요.')
        temperature=body.get('storageTemperatureC')
        if type(temperature) not in (int,float) or not math.isfinite(temperature):
            return self.unavailable('TEMPERATURE_UNKNOWN','실제 보관 온도를 확인해 주세요.')
        matched=[r for r in entry['rules'] if r['storageLocation']==body.get('storageLocation')
                 and r['foodState']==body.get('foodState') and r['isOpened']==body['isOpened']
                 and r.get('minTemperatureC',-100)<=temperature<=r.get('maxTemperatureC',100)]
        if len(matched)!=1:
            return self.unavailable('UNSUPPORTED_CONDITION','현재 식품 상태·보관 위치·개봉·온도 조건의 기준이 없습니다. 직접 입력해 주세요.')
        rule=matched[0]
        suggested,maximum=self.period_dates(rule,stocked)
        return dict(predictable=True,source='RULE_BASED',referenceVersion=self.table['referenceVersion'],
            ingredientId=identifier,ingredientName=entry['ingredientName'],ruleId=rule['ruleId'],
            recommendedMinDays=(suggested-stocked).days,recommendedMaxDays=(maximum-stocked).days,
            recommendedDate=suggested.isoformat(),periodAnchor=rule['periodAnchor'],
            sourceReferences=[self.table['sources'][key] for key in rule['sourceIds']],
            conditions=self.rule_conditions(rule),limitations=[DISCLAIMER,*rule['limitations']],requiresConfirmation=True,
            recommendationPast=suggested<as_of,guidanceType='DURATION')
