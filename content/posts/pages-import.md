{"title": "GitHub Pages로 기술 블로그 이관 및 코드 하이라이팅 적용", "date": "2026-12-22", "category": "Dev", "topic": "개발 도구", "series": "블로그 개발기", "order": 1}
이 블로그를 옮기면서 소스 코드가 제대로 옮겨졌는지 확인하고 싶었다. 코드 블록에 색을 입히고 나면 같은 코드라도 HTML은 전혀 다르게 생겼다.

~~~python
from html.parser import HTMLParser

class Code(HTMLParser):
    def handle_data(self, text):
        print(text, end='')

Code().feed('<span>if</span> x &lt; 2:')
~~~

출력은 if x < 2: 이다. 실제로는 각 pre 안쪽에서만 텍스트를 꺼내고 줄바꿈도 보존해야 한다. 파이썬 코드에서 공백을 전부 지운 다음 비교하면 들여쓰기가 잘못된 경우를 못 찾는다.

## 글 개수가 다르다

같은 글을 Medium과 Notion에 따로 저장해둔 경우가 있었다. 블로그에서는 기존 주소로 각각 열 수 있도록 두고, 글 목록에서는 하나만 보이도록 했다. 그래서 파일 수와 목록에 보이는 개수가 다르다. 누락 여부를 확인하려면 목록에 보이는 개수보다 원래 글에 대응하는 경로가 있는지 먼저 확인해야 한다.

## 실제 블로그 코드

현재 [syntax.py](https://github.com/bolero2/bolero2.github.io/blob/master/syntax.py)에서는 Pygments로 코드에 색을 입히기 전의 문자열을 가지고 있다가, 변환한 code 태그에서 다시 꺼내서 비교한다. 두 값이 같은 경우에만 원래 코드 블록을 교체한다.

그런데 [Mermaid로 작성한 그림](/posts/blog-operations/)은 어떻게 할까? 이 경우에는 Markdown에서 만들어준 language-mermaid 클래스를 그대로 두고, 브라우저에서 해당 코드만 찾아 다이어그램을 그린다. 렌더링에 실패하면 적어도 무슨 내용을 그리려고 했는지는 볼 수 있도록 원문은 남겨뒀다.

## 그림 밑에 붙은 ALT

[Vim 글](/posts/vim/)의 스크린샷 밑에 VMWare PlayerALT라고 적혀 있었다. VMWare Player까지는 내가 썼는데 뒤에 붙은 ALT는 뭘까?

Notion에서 그림의 설명 부분을 가져올 때 대체 텍스트를 입력하는 버튼의 글자까지 같이 가져온 것이었다. 이미지 개수를 세어봤을 때는 원본과 똑같았다. 그림이 한 장도 빠지지 않았으니 당연하다.

그렇다고 글 전체에서 ALT를 찾아서 지워 버리면 키보드의 ALT 키에 대해 설명한 부분까지 없어질 수 있다. 원본에서 버튼이 어디 있는지 확인하고 캡션에 딸려 온 부분만 제거했다. URL 뒤에 붙은 경우에는 원래 연결되어 있던 주소로 클릭이 되는지도 같이 확인했다.
