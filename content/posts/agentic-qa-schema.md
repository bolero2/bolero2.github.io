{"title": "JSON Schema를 이용한 Agentic QA 테스트 결과 검증", "date": "2026-12-22", "category": "Agents", "topic": "개발 도구", "series": "Agentic QA 개발기", "order": 4}
## 0. Intro

~~~json
{
  "test_cases": [
    {"tc_id": "TC-001", "result": "PASS"}
  ]
}
~~~

[이전 글](/posts/agentic-qa-prompt/)에서 이미지 2장을 선택하고 CSV 파일을 다운로드했다. 위 결과를 보면 일단 PASS이다. 그럼 어떤 이미지 2장을 선택했을까? 다운로드한 파일은 어디에 있을까?

처음부터 결과에 이런 내용들을 작성하도록 프롬프트에 추가하면 된다. 그런데 테스트가 끝난 뒤에 내가 저 JSON 파일을 열어서 항목이 전부 들어있는지 일일이 확인해야 한다면 어떨까?

## 1. JSON Schema

Python에서 JSON 파일을 읽을 때 보통 아래와 같이 읽을 것이다.

~~~python
import json

doc = json.loads('{"test_cases":[{"tc_id":"TC-001","result":"PASS"}]}')
print(doc["test_cases"][0]["result"])
~~~

~~~text
PASS
~~~

그런데 `PASS`를 `PSS`라고 작성해도 에러가 발생하지 않는다. 둘 다 문자열이다. 그럼 이 값에 PASS, WARN, FAIL, NA 4개만 입력할 수 있도록 해보자.

~~~bash
python -m pip install 'jsonschema>=4.18,<5'
~~~

아래부터는 Python 코드들을 같은 파일에 순서대로 작성하면 된다. 먼저 위에서 작성한 `doc`을 그대로 사용해보자.

~~~python
from jsonschema import Draft202012Validator

index_schema = {
    "type": "object",
    "required": ["test_cases"],
    "properties": {
        "test_cases": {"type": "array", "items": {"type": "object"}}
    }
}

index = Draft202012Validator(index_schema)
tc = doc["test_cases"][0]
tc["result"] = "PSS"
print(index.is_valid(doc))
~~~

~~~text
True
~~~

위에서 스키마를 작성했는데도 그대로 통과했다. `items` 부분을 보자. 배열의 각 원소가 Object인지까지만 확인한다. 따라서 여기에 빈 Object인 `{}`를 넣어도 통과한다.

실제 QA 결과를 저장할 때도 전체 목록과 Test Case 한 개에 해당하는 스키마를 따로 만들었다. 전체 목록에는 실행 ID, 환경, 집계 결과 등도 들어가는데 위에서는 이 부분을 생략했다. 그럼 Test Case 한 개는 어떻게 확인할까?

## 2. Test Case 한 개에 대한 스키마 작성

아래 내용을 `tc.schema.json`으로 저장해보자. 실제로 사용한 필드 중 제목, 시나리오, 시작 및 종료 시각 등을 생략하고 다운로드 결과와 관련된 항목만 남겼다. `actions`와 `csv`는 이 예제에서 사용할 파일의 경로이다.

~~~json
{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "type": "object",
  "required": ["tc_id", "result", "evidence", "notes"],
  "properties": {
    "tc_id": {"type": "string", "pattern": "^TC-[0-9]{3,}$"},
    "result": {"enum": ["PASS", "WARN", "FAIL", "NA"]},
    "notes": {"type": "string"},
    "evidence": {
      "type": "object",
      "properties": {
        "actions": {"type": "string", "minLength": 1},
        "csv": {"type": "string", "minLength": 1}
      }
    }
  },
  "if": {"properties": {"result": {"const": "PASS"}}, "required": ["result"]},
  "then": {
    "properties": {
      "evidence": {"required": ["actions", "csv"]}
    }
  },
  "allOf": [
    {
      "if": {"properties": {"result": {"const": "NA"}}, "required": ["result"]},
      "then": {"properties": {"notes": {"pattern": "\\S"}}}
    }
  ]
}
~~~

이 예제에서는 다운로드가 성공했을 때만 두 파일의 경로를 필수로 지정했다. API에서 500 에러가 발생하여 다운로드 자체가 안 됐는데 CSV를 필수로 지정하면 어떻게 될까? 정작 오류가 발생한 경우에 결과를 저장할 수 없게 된다.

그리고 `properties`에 작성했다고 해서 필수 항목이 되는 것은 아니다. `evidence`를 반드시 작성하도록 한 부분은 제일 위에 있는 `required`이다. PASS일 때 `evidence` 안에 어떤 항목을 작성해야 하는지는 그 아래 `then`에서 확인한다. 두 조건은 예제를 위해 추가했다.

~~~python
from pathlib import Path

schema = json.loads(Path("tc.schema.json").read_text(encoding="utf-8"))
Draft202012Validator.check_schema(schema)
case = Draft202012Validator(schema)

def errors(record):
    return sorted((e.json_path, e.validator) for e in case.iter_errors(record))

print(errors(tc))
tc.update(result="PASS", notes="", evidence={})
print(errors(tc))
tc.update(result="NA", notes="   ")
print(errors(tc))
tc["notes"] = "테스트용 이미지가 등록되어 있지 않음"
print(errors(tc))
~~~

~~~text
[('$', 'required'), ('$', 'required'), ('$.result', 'enum')]
[('$.evidence', 'required'), ('$.evidence', 'required')]
[('$.notes', 'pattern')]
[]
~~~

첫 번째 줄에서 `required`가 두 번 출력됐다. `evidence`와 `notes`가 없기 때문이다. 그럼 두 번째 줄은? 이번에는 `evidence`가 있지만 그 안에 `actions`와 `csv`가 없다. 어떤 항목이 없는지 메시지까지 확인하고 싶으면 `e.validator` 대신 `e.message`를 출력하면 된다.

참고로 NA일 때 사유에 공백만 입력하면 어떻게 될까? 공백 세 개도 길이가 3인 문자열이라 `minLength`를 1로 하면 통과한다. 그래서 공백이 아닌 문자가 한 개 이상 포함되어 있는지 확인했다. JSON 파일에서는 역슬래시도 Escape를 해야 하므로 두 번 작성했다.

## 3. 여러 개의 Test Case 검증하기

그러면 전체 목록의 스키마에서 `items`에 위에서 작성한 스키마를 넣으면 되지 않을까? 가능하다. Python에서 아래와 같이 바꿔보자.

~~~python
from copy import deepcopy

combined = deepcopy(index_schema)
combined["properties"]["test_cases"]["items"] = schema
both = Draft202012Validator(combined)

doc["test_cases"].append({"tc_id": "TC-002", "result": "PSS"})
print(index.is_valid(doc))
for error in both.iter_errors(doc):
    print(error.json_path, error.message)
~~~

~~~text
True
$.test_cases[1] 'evidence' is a required property
$.test_cases[1] 'notes' is a required property
$.test_cases[1].result 'PSS' is not one of ['PASS', 'WARN', 'FAIL', 'NA']
~~~

두 번째 Test Case의 `result`에서 문제가 발생했다는 것까지 확인할 수 있다.

실제 기록 프로그램에서는 Run을 시작할 때 복사해 둔 스키마 파일을 읽어서 각각 Validator를 만든다. 하나의 Test Case가 끝날 때마다 그 항목을 먼저 검증해서 목록에 반영한다. 마지막에 저장된 목록을 다시 읽었을 때는 어떻게 할까?

1. 동일한 Test Case ID가 두 번 들어가 있는지 확인한다.
2. 전체 목록을 검증한다.
3. 배열을 순회하면서 개별 Test Case를 다시 검증한다.
4. 각 판정의 개수를 다시 계산해서 저장한 값과 비교한다.

여기서 3번을 생략하면 제일 처음에 작성한 것처럼 ID와 판정만 남아 있어도 전체 목록 검사를 통과할 수 있다. 저장할 때 한 번 검증했는데 왜 또 해야 하는지 궁금하다면 위 코드에서 마지막에 `append()`한 부분을 보면 된다. 파일을 읽는 입장에서는 이 값이 어떤 과정을 거쳐서 추가됐는지 알 수 없다.

## 4. 검증을 통과한 PASS

테스트 결과를 아래와 같이 수정해보자.

~~~python
tc.update(result="PASS", notes="", evidence={
    "actions": "actions.json", "csv": "download.csv"
})
doc["test_cases"] = [tc]
print(both.is_valid(doc))
~~~

~~~text
True
~~~

그런데 아직 파일을 한 개도 생성하지 않았다. `download.csv`라는 문자열이 있다는 것까지만 확인했기 때문이다. 임시 디렉토리에 파일을 한 개씩 만들어보자.

~~~python
import csv
from collections import Counter
from tempfile import TemporaryDirectory

def compare(root, record):
    actions = root / record["evidence"]["actions"]
    download = root / record["evidence"]["csv"]
    for path in (actions, download):
        if not path.is_file():
            return "파일 없음", path.name

    selected = json.loads(actions.read_text(encoding="utf-8"))["selected"]
    with download.open(encoding="utf-8", newline="") as f:
        actual = [int(row["image_id"]) for row in csv.DictReader(f)]
    expected, got = Counter(selected), Counter(actual)
    return {"누락": dict(expected - got), "추가": dict(got - expected)}

with TemporaryDirectory() as tmp:
    root = Path(tmp)
    (root / "actions.json").write_text('{"selected":[17,42]}', encoding="utf-8")
    print(compare(root, tc))
    for rows in ["42\n17\n17\n", "42\n17\n"]:
        (root / "download.csv").write_text("image_id\n" + rows, encoding="utf-8")
        print(both.is_valid(doc), compare(root, tc))
~~~

~~~text
('파일 없음', 'download.csv')
True {'누락': {}, '추가': {17: 1}}
True {'누락': {}, '추가': {}}
~~~

두 번째 줄과 세 번째 줄에서 바뀐 부분은 CSV의 마지막 행 한 개이다. 두 경우 모두 스키마 검증 결과는 True이다. 하지만 두 번째 결과를 PASS로 보고서에 작성하면 안 된다. 17번 이미지가 한 번 더 들어갔다.

위 예제에서는 내가 만든 디렉토리와 파일명만 사용했다. 실제로는 다른 Test Case에서 받은 CSV가 섞이는 경우도 확인해야 한다. 마침 이전에 선택한 이미지도 17, 42였다면 위 코드로는 구분할 수 없다. 그래서 [앞에서 다운로드 요청과 결과물을 같이 확인했던 것](/posts/agentic-qa-evidence/)이다.
