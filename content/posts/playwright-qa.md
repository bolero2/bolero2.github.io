{"title": "Claude Code와 Playwright를 이용한 QA 재현 및 검증", "date": "2026-12-22", "category": "Agents", "topic": "개발 도구", "series": "블로그 개발기", "order": 3}
## 0. Intro

Claude Code로 기능을 하나 구현하고 나서 테스트를 해달라고 했다. 테스트가 통과했다고 하면, 뭘 보고 통과했다고 한 걸까?

예를 들어 블로그에 제목 오름차순 정렬을 추가했다고 하자. 정렬 옵션을 클릭한 화면을 캡처해놨다. 선택한 값은 ‘제목 오름차순’이다. 그런데 아래 글 목록은 그대로라면?

## 1. 일단 순서를 반대로 바꿔보자

QA 자동화 작업에서 하던 확인 방법을 이 블로그에 적용해봤다. Python에서 Playwright를 사용했다.

~~~python
from playwright.sync_api import sync_playwright

with sync_playwright() as p:
    browser = p.chromium.launch()
    page = browser.new_page()
    page.goto('https://bolero2.github.io/')
    titles = page.locator('.row:visible b')

    page.select_option('#sort', 'title-asc')
    asc = titles.all_text_contents()
    page.select_option('#sort', 'title-desc')
    desc = titles.all_text_contents()

    assert len(set(asc)) > 1
    assert asc != desc
    assert asc == list(reversed(desc))
    browser.close()
~~~

목록이 비어있을 때를 생각해보자. 빈 List를 뒤집어도 빈 List다. 그래서 첫 번째 assert를 추가했다. 참고로 이 예제에서는 정렬 기준상 같은 제목이 없다고 가정했다.

그런데 위 코드는 오름차순과 내림차순을 반대로 구현해도 통과한다. 둘 다 날짜순으로 정렬해놓고 한쪽을 뒤집기만 해도 통과할 수 있다.

## 2. 기대하는 결과를 따로 만들어놓기

그래서 기능 테스트를 할 때는 입력을 고정해놓는 게 편하다. 제목의 순서와 날짜 순서가 우연히 같아지지 않도록 해보자.

~~~text
제목       작성일
가 10      2025-01-02
가 2       2025-01-03
나 1       2025-01-01
~~~

이 블로그는 숫자를 비교하도록 설정해두었다. 따라서 제목 오름차순은 가 2, 가 10, 나 1이다. 날짜 오름차순으로 정렬하면 나 1, 가 10, 가 2가 된다. 위의 예제보다 데이터가 훨씬 적어도 이쪽이 오류를 찾기는 더 쉽다.

실제 블로그의 [search.js](https://github.com/bolero2/bolero2.github.io/blob/master/site/search.js)를 사용하고, 글 목록만 위의 세 개로 바꿔서 로컬에서 실행해봤다. 정렬한 다음 새로고침한 결과이다.

~~~text
?sort=date-asc     ['나 1', '가 10', '가 2']
?sort=title-asc    ['가 2', '가 10', '나 1']
~~~

## 3. 다른 세션에서 실행하기

[작업을 이어서 할 때](/posts/handoff/)와 마찬가지로 QA를 할 때도 이전 대화가 있어야만 실행할 수 있으면 상당히 불편하다. 위의 경우라면 다음 정도를 남겨두면 된다.

~~~text
초기 상태    검색어 없음, 전체 분류
입력         가 10, 가 2, 나 1
동작         제목 오름차순 선택 후 새로고침
기대값       가 2, 가 10, 나 1
추가 확인    주소에 sort=title-asc가 남아 있는지 확인
~~~

이제 새 세션에서 주소와 입력을 알려주고 같은 순서로 실행해 달라고 할 수 있다. 실패했다면 어떤 단계에서 어떤 순서로 나왔는지도 같이 받는다. 화면 전체를 캡처한 이미지 한 장에서 글 제목을 하나씩 비교하는 것보다 훨씬 편하다.

[Playwright Python 설치 방법](https://playwright.dev/python/docs/intro)

같은 방법으로 파일 등록을 테스트하다 보면 입력한 값 외에 하나 더 필요한 게 있다. 두 번째 테스트를 시작할 때 첫 번째 테스트에서 올린 파일이 남아 있을 수도 있다. 이 부분은 [Agentic QA를 진행하면서 테스트 환경을 분리한 과정](/posts/agentic-qa-run/)에 따로 정리했다.
