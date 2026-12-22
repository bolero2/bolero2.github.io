{"title": "Agentic QA 실행 프롬프트 생성과 입력값 검증", "date": "2026-12-22", "category": "Agents", "topic": "개발 도구", "series": "Agentic QA 개발기", "order": 3}
## 0. Intro

~~~text
첨부한 엑셀 파일을 읽고 Playwright MCP를 사용해서 QA를 진행해줘.
테스트가 끝나면 결과를 보고서로 작성해줘.
~~~

만약 이렇게 입력했다면 어떤 파일을 읽었을까?

~~~text
.
├── download.xlsx
├── download_v2.xlsx
└── download_v2_수정.xlsx
~~~

나는 보통 제일 마지막에 수정한 파일을 열어본다. 그런데 마지막 파일은 다음 버전에 추가될 기능을 정리하다가 저장한 파일이고, 오늘 테스트할 버전은 두 번째 파일이라고 해보자. 파일을 전부 열어봐도 내가 어느 버전을 테스트하려고 했는지 알 수가 없다.

QA를 시작하기 전에 내가 직접 파일을 선택해 주면 된다. 그럼 새벽에 실행하도록 예약해 둔 경우에는 어떻게 할까?

## 1. Agent에 입력한 프롬프트

QA 진행 방법은 매번 동일한데 실행할 때마다 달라지는 값들이 있다. 그래서 공통으로 사용할 지시 사항은 Markdown 파일에 작성해 두고, 실행할 때 필요한 값들만 별도의 파일에 작성했다. 이때 한 번의 실행을 Run이라고 하겠다.

사내에서 사용한 파일에서 서비스와 관련된 내용을 걷어내고, 이미지 다운로드를 테스트하는 예제로 다시 작성했다. 아래 내용을 `prompt.txt`로 저장해보자.

~~~text
작업 경로=<QA_WORKSPACE_DIR>
실행 ID=<QA_RUN_ID>
RUN_MODE=interactive
TEST_CASE_FILE=<QA_WORKSPACE_DIR>/<TEST_CASE_FILENAME>

작업 경로의 QA_INSTRUCTIONS.md를 먼저 읽어라.
테스트 목록은 TEST_CASE_FILE에 지정한 파일에서만 읽어라.
파일을 읽을 수 없으면 다른 파일을 찾아서 진행하지 말고
어느 파일에서 문제가 발생했는지 기록한 뒤 종료해라.

첫 번째 시트에서 ID, 사전 조건, 수행 절차, 기대 결과를 읽어라.
테스트를 시작하기 전에 수행할 ID를 순서대로 기록해라.
각 항목이 끝날 때마다 관찰한 내용과 판정 근거를 저장해라.
브라우저가 종료되어 수행하지 못한 항목은 NA로 채우지 마라.
마지막에 처음 기록한 ID와 결과가 있는 ID를 비교해라.
~~~

그런데 이대로 입력하면 작업 경로가 어디인가? 위 내용 중에 `<QA_WORKSPACE_DIR>`라고 작성한 곳이 두 군데 있다. 두 곳 모두 이번에 사용할 절대 경로로 변경해야 한다.

실제 실행 스크립트에서는 작업 경로, 실행 ID, 실행 모드를 받아서 해당 Run의 디렉토리에 `inputs/prompt.txt`를 생성한다. 여기서 내가 한 가지 더 확인해야 할 부분이 있다. **테스트 파일명은 위 세 개의 값에 포함되어 있지 않다.**

## 2. 프롬프트 생성 결과 확인

파일명까지 지정하지 않은 상태에서 어디까지 진행되는지 확인해보자. 아래 코드는 기존 생성기에서 값이 바뀌는 부분만 간단히 옮겨봤다. Python 3.9 이상에서 실행하면 된다.

~~~python
from pathlib import Path
import re

def render(template, workspace, run_id, mode):
    if mode not in ("interactive", "unattended"):
        raise ValueError(mode)

    text = template.replace("<QA_WORKSPACE_DIR>", workspace)
    text = text.replace("<QA_RUN_ID>", run_id)
    return re.sub(r"(?m)^RUN_MODE=\S+[ \t]*$", f"RUN_MODE={mode}", text)

template = Path("prompt.txt").read_text(encoding="utf-8")
text = render(template, "/tmp/photo", "run-01", "unattended")
print(*text.splitlines()[:4], sep="\n")
~~~

~~~text
작업 경로=/tmp/photo
실행 ID=run-01
RUN_MODE=unattended
TEST_CASE_FILE=/tmp/photo/<TEST_CASE_FILENAME>
~~~

작업 경로는 두 군데 다 변경됐다. `RUN_MODE`도 변경됐다. 파일명은 그대로 남아 있다. 실제 생성기도 작업 경로와 실행 ID가 남아 있는지, 지정한 모드가 한 줄에 제대로 들어갔는지 확인한다. 파일명을 정하는 작업은 따로 두었다.

나는 여기서 생성한 프롬프트를 바로 Agent에게 넘겨도 될지 궁금했다. 그래서 테스트 파일을 지정하는 부분까지 예제에 추가해봤다. 이전 코드 아래에 이어서 작성하면 된다.

~~~python
from tempfile import TemporaryDirectory

def prepare(root, filename, mode, template):
    root = root.resolve()
    if not filename or Path(filename).name != filename:
        raise ValueError("파일명 확인")

    path = (root / filename).resolve(strict=True)
    if path.parent != root or path.suffix != ".xlsx" or not path.is_file():
        raise ValueError("테스트 파일 확인")
    with path.open("rb") as f:
        f.read(1)

    text = render(template, str(root), "run-01", mode)
    text = text.replace("<TEST_CASE_FILENAME>", filename)
    if re.search(r"<[A-Z_]+>", text):
        raise ValueError("치환되지 않은 값")

    for key, value in [("RUN_MODE", mode), ("TEST_CASE_FILE", str(path))]:
        lines = [s for s in text.splitlines() if s.startswith(key + "=")]
        if lines != [f"{key}={value}"]:
            raise ValueError(key)
    return text

with TemporaryDirectory() as tmp:
    root = Path(tmp)
    (root / "download_v2.xlsx").touch()
    for filename, src in [
        ("download.xlsx", template),
        ("download_v2.xlsx", template + "\nRUN_MODE=interactive"),
        ("download_v2.xlsx", template),
    ]:
        try:
            prompt = prepare(root, filename, "unattended", src)
            print(prompt.splitlines()[3].split("/")[-1])
        except FileNotFoundError:
            print("파일 없음")
        except ValueError as e:
            print("중단", e)
~~~

~~~text
파일 없음
중단 RUN_MODE
download_v2.xlsx
~~~

두 번째 결과를 보자. `re.sub()`는 일치하는 부분을 모두 변경한다. 따라서 실행 모드가 두 번 작성되어 있으면 두 줄 다 `RUN_MODE=unattended`로 변경된다. 원하는 문자열이 포함되어 있는지만 확인해보면 정상이다. 위에서는 해당하는 줄을 리스트에 넣어서 원소가 한 개일 때만 통과하도록 했다.

파일명 치환과 중복 검사까지 추가한 부분은 이 예제에서 해본 것이다. 그리고 테스트에 사용한 파일은 `touch()`로 만든 빈 파일이다. 경로를 찾아서 읽기 모드로 열 수 있는지만 확인했다. 당연히 이 파일로 엑셀 시트를 읽으려고 하면 실패한다.

## 3. 공통 지시 사항에는 어떤 내용을 작성했을까?

예를 들어 엑셀에 아래와 같이 작성되어 있다고 해보자.

| ID | 사전 조건 | 수행 절차 | 기대 결과 |
| --- | --- | --- | --- |
| TC-001 | 이미지 3장 등록 | 1, 3번 선택 후 CSV 다운로드 | 선택한 이미지의 ID만 저장 |

화면에서 다운로드 버튼을 클릭하고 파일이 생성된 것까지 확인했다. 이걸 PASS로 처리해도 될까? 2번 이미지가 포함되어 있는지는 파일을 열어봐야 알 수 있다. 그럼 아래 내용을 `QA_INSTRUCTIONS.md`에 추가해보자.

~~~text
[다운로드 검증]
1. 선택하기 전에 화면의 각 행 번호와 이미지 ID를 같이 기록해라.
   행 번호를 이미지 ID로 사용하지 마라.
2. 다운로드 버튼을 한 번 클릭해라. 요청이 여러 번 발생하면
   각각의 요청 시각, 선택 ID, 응답 상태를 기록해라.
3. 이번 클릭으로 받은 파일을 열고 image_id 열을 읽어라.
   이전 테스트에서 받은 파일을 대신 사용하지 마라.
4. 선택한 ID 목록과 CSV의 ID 목록을 각각 출력해라.
   행 순서는 달라도 된다. 같은 ID가 여러 번 나온 경우 횟수까지 비교해라.
5. 일치하지 않으면 누락된 ID와 추가된 ID를 기록하고 FAIL로 판정해라.
   파일을 열지 못한 경우 비교했다고 작성하지 마라.
~~~

여기서 4번의 마지막 문장을 빼면 어떤 차이가 있을까?

~~~python
from collections import Counter

selected = [17, 42]
downloaded = [42, 17, 17]

print(set(selected) == set(downloaded))
print(Counter(selected) == Counter(downloaded))
print(Counter(downloaded) - Counter(selected))
~~~

~~~text
True
False
Counter({17: 1})
~~~

17번 이미지가 한 번 더 들어갔다. 중복을 허용하지 않는 다운로드라면 실패이다. 반대로 동일한 이미지를 여러 번 선택할 수 있는 경우에는 기대하는 개수부터 달라진다. 이런 부분은 테스트할 기능에 따라 직접 작성해야 한다.

## 4. RUN_MODE

마지막으로 위에서 `interactive`를 `unattended`로 변경한 이유를 알아보자. 예를 들어 로그인에 필요한 계정이 준비되어 있지 않다고 해보자.

~~~text
[계정 사전 조건 확인]
interactive
- 계정 준비 여부를 사용자에게 확인해라.
- 대화창에 비밀번호를 입력하도록 요청하지 마라.

unattended
- 사용자 응답을 기다리지 마라.
- 누락된 사전 조건만 기록하고 이번 실행을 종료해라.

실행 모드가 지정되지 않았다면 두 모드 중 하나를 임의로 선택하지 마라.
~~~

새벽에 실행하도록 해두고 다음 날 아침에 확인했는데, 첫 번째 질문에서 내 답변을 기다리고 있다면 테스트는 한 개도 진행되지 않았을 것이다. 반대로 내가 바로 옆에서 확인할 수 있는데 준비가 안 됐다고 매번 종료해버리면 그때마다 다시 실행해야 한다.

그리고 두 경우 모두 테스트 계정이 없다는 이유로 다운로드 기능에 FAIL을 기록할 수는 없다. 아직 다운로드 버튼이 있는 화면까지 가지도 못했다.

[다음 글에서는 테스트를 수행한 뒤 저장하는 JSON을 확인해보자.](/posts/agentic-qa-schema/)
