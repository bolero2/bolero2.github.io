{"title": "블로그 운영법 — Codex와 Claude Code로 GitHub Pages 관리하기", "date": "2026-12-22", "category": "Agents", "topic": "개발 도구", "series": "블로그 개발기", "order": 2}
## 0. Intro

처음에 내가 하려고 했던 건 이력서 정리였다.

일단 내가 뭘 했는지부터 알아야 하니, 예전에 작성한 글들을 찾아봤다. Medium에도 있고 Notion에도 있고, GitHub에도 있다. 맥북의 메모에 적어놓은 것도 상당히 많았다. 정작 한참 개발할 때는 글을 써놓지 않아서 Git Log를 뒤져봐야 하는 경우도 있었다.

그런데, 요즘은 Claude Code나 Codex로 개발을 많이 하니까 그때 대화한 내용도 남아있지 않나?

여기서부터 일이 좀 커졌다. 개발한 내용을 찾아서 글감을 정리하고, 여기저기 올려놓은 글들을 이 블로그로 옮겼다. 글을 수정할 수 있는 페이지도 만들었다. 그러다 보니 나중에는 블로그를 관리하는 Agent까지 만들고 있었다.

## 1. 모두에게 사랑받을 수 있는 Vim

[모두에게 사랑받을 수 있는 Vim](/posts/vim/)은 내가 예전에 쓴 글이다.

새로 작성할 글의 제목이 전부 질문하는 식으로 되어있길래, 제목만 보고도 무슨 내용인지 알 수 있게 바꿔달라고 했다. 그 다음에 기존 글의 제목도 좀 수정해달라고 했다.

~~~text
모두에게 사랑받을 수 있는 Vim
        ↓
Vim의 편집 모드와 커서 이동, 복사 및 붙여넣기
~~~

아니… 위에 있는 건 내가 지은 제목인데?

내가 얘기한 ‘기존 글’에는 이번에 Agent가 작성해서 이미 올려놓은 글도 있었다. 그런데 Agent 입장에서는 둘 다 이미 올라가 있는 글이다. 결국 이관한 글 55개의 제목을 Git에서 다시 가져오고, 새로 작성했던 글 3개의 제목만 수정된 상태로 두었다.

이걸 다음에 Claude Code를 열 때마다, Codex를 열 때마다 설명하고 싶지는 않았다. 그래서 [SKILL.md](https://github.com/bolero2/bolero2.github.io/blob/master/.agents/skills/blog-maintain/SKILL.md)에 내가 지은 원제는 유지하도록 적어뒀다.

## 2. 원문이 어디에 있나?

[Kubernetes와 Kubeflow Pipelines 설치 글](/posts/kubeflow-gpu/)은 옮겨놓고 읽어보니 너무 짧았다. 분명히 내가 이걸 설치하면서 굉장히 길게 써놨는데, 정작 GPU를 사용하는 부분까지 가지도 못하고 글이 끝났다.

[Medium에 올렸던 글](/posts/kubeflow-medium/)은 거기까지가 맞았다. 길게 써놓은 건 Notion에 있었다. 두 글을 합쳐 버리면 다음에 또 어디까지가 원래 글인지 헷갈릴 것 같아서 제목 아래에서 판본을 바꿔 볼 수 있도록 했다.

반대로 외장하드 마운트 관련 글은 첫 번째 소제목에 코드 블록 하나만 있고 내용이 없었다. 원본을 다시 열어봤다. 거기도 비어있었다… 이건 그냥 블로그에서 삭제했다.

그래서 이관할 때는 원래 작성했던 글과 비교한다. 일단 옮긴 다음부터는 [bolero2.github.io](https://github.com/bolero2/bolero2.github.io)에서 수정한다. 같은 글을 수정하러 Notion과 Medium을 다시 돌아다닐 필요가 없다.

## 3. 웹에서 수정한 다음에 로컬에서 작업하면?

[관리 페이지](/admin/)에서 글을 수정하면 GitHub에 Commit이 하나 생긴다. 당연히 내 MacBook에 있는 파일은 그대로이다.

그래서 일단 pull부터 받는다. 내가 사용하는 경로로 적어보면 아래와 같다.

~~~bash
cd ~/main/github/bolero2.github.io
git status -sb
git pull --ff-only origin master
~~~

위 명령은 master에서 다른 작업을 하고 있지 않을 때의 예이다. Agent가 작업을 시작할 때는 아래와 같이 [스크립트](https://github.com/bolero2/bolero2.github.io/blob/master/scripts/blog.sh)를 실행하도록 해뒀다. 위, 아래 둘 다 실행할 필요는 없다.

~~~bash
bash scripts/blog.sh sync
~~~

origin을 확인하고 fetch한 다음, 현재 브랜치가 master이고 수정 중인 파일이 없을 때만 fast-forward한다. 다른 세션에서 작성 중인 글이 있으면 일단 멈추고 git status부터 확인한다.

~~~mermaid
flowchart TD
    accTitle: 웹 수정과 로컬 원고가 GitHub Pages에 반영되는 과정
    A[웹 관리 페이지] -->|저장| B[GitHub master]
    B -->|sync| C[로컬 저장소]
    C --> D[Agent와 원고 작성]
    D --> E[미리보기 및 검토]
    E -->|발행 요청 후 push| B
    B --> F[GitHub Actions]
    F -->|빌드 및 검사 통과| G[GitHub Pages]
~~~

참고로 이 블로그에 저 그림도 이미지 파일로 만들어서 올린 게 아니다. Markdown에 Mermaid로 작성했다. 그림 아래의 ‘Mermaid 원문 보기’를 눌러보면 된다.

## 4. Skill과 Agent

예를 들어 RustFS에 올린 PR 두 개를 가지고 글을 쓴다고 하자. 한쪽은 [FTPS 파일 업로드](/posts/rustfs-ftps-amqp/)이고, 다른 한쪽은 [AMQP에 전달되는 메시지 구조](/posts/rustfs-amqp/)를 수정한 내용이다.

처음부터 “RustFS에 대해서 글 하나 작성해줘”라고 하면 내가 RustFS를 사용한 얘기를 할지, 코드를 수정한 얘기를 할지, 설치 방법부터 설명할지 모르겠다. 일단 내가 올린 PR부터 찾아서 변경한 코드와 테스트를 확인해야 한다.

이 블로그에서는 이런 작업을 아래와 같이 나눴다.

| Agent | RustFS 글을 예로 들면 |
| --- | --- |
| blog-researcher | Fork와 원본 저장소에서 직접 올린 PR, 병합 여부, 변경 코드를 확인한다. |
| blog-writer | 16MiB와 16MiB + 1byte 파일을 업로드할 때 어떤 차이가 있는지 예제를 작성한다. |
| blog-reviewer | 실제 코드에서 조건이 `<`인지 `<=`인지, 예제에 내부 데이터가 들어가지는 않았는지 확인한다. |
| blog-publisher | 발행할 파일만 Commit하고 배포된 글에서 코드와 그림을 확인한다. |
| blog-manager | 기존에 작성한 글이 있는지 확인하고 필요한 작업을 나눠서 결과를 정리한다. |

그럼 오타 하나 수정할 때도 Agent 5개를 띄우나? 그건 그냥 수정하면 된다.

글을 작성하는 방법이나 공개하면 안 되는 내용은 공통으로 사용한다. 이게 blog-maintain이라는 Skill이다. [Codex Agent](https://github.com/bolero2/bolero2.github.io/tree/master/.codex/agents)는 TOML, [Claude Code Agent](https://github.com/bolero2/bolero2.github.io/tree/master/.claude/agents)는 Markdown으로 작성했다. Claude Code 쪽 Skill은 같은 디렉터리를 Symbolic Link로 연결해뒀다.

## 5. 실제로 글 작성하기

Codex에서는 `$blog-maintain`, Claude Code에서는 `/blog-maintain`을 사용한다. 예를 들어 다음과 같이 요청할 수 있다.

~~~text
RustFS의 FTPS 관련 PR과 테스트 코드를 확인해줘.
이미 작성한 글이 있으면 그 글에서 설명이 빠진 부분을 찾아줘.
파일 크기가 정확히 16MiB일 때와 1byte 더 클 때를 비교하고,
직접 실행한 결과와 코드를 읽어서 확인한 내용을 구분해줘.
일단 로컬에서만 확인할게.
~~~

다음에 Qwen Code로 작업할 경우를 위해 [QWEN.md](https://github.com/bolero2/bolero2.github.io/blob/master/QWEN.md)도 추가해뒀다. 여기서도 [AGENTS.md](https://github.com/bolero2/bolero2.github.io/blob/master/AGENTS.md)와 같은 Skill을 읽도록 했다. Qwen Code에서 별도로 Agent 5개를 실행해본 건 아니다. [Qwen Code 문서](https://qwenlm.github.io/qwen-code-docs/en/)도 참고했다.

다른 도구를 쓰더라도 아래 파일을 알려주면 된다.

~~~text
AGENTS.md와 .agents/skills/blog-maintain/SKILL.md를 먼저 읽어줘.
현재 Git 상태를 확인하고 위의 규칙에 맞춰 작업해줘.
~~~

저장소를 열어보면 content/articles에는 예전에 옮긴 HTML 글들이 있고, content/posts에는 새로 작성한 Markdown 글들이 있다. 지금 읽고 있는 [이 글의 원본](https://github.com/bolero2/bolero2.github.io/blob/master/content/posts/blog-operations.md)도 여기에 있다. 상단 ‘블로그 운영법’과 글 목록에서 같은 파일을 사용한다.

## 6. 올리기 전에

아직 공개하지 않은 글은 content/drafts에 넣는다. 이 폴더는 Git에서 제외해뒀다. 회사에서 사용한 실제 데이터, 화면 캡처, 대화 기록 등은 여기에도 넣지 않는다. 코드로 설명해야 한다면 간단한 데이터를 새로 만들어서 실행해본다.

~~~bash
bash scripts/blog.sh preview
python3 -m http.server 8000 --bind 127.0.0.1 --directory preview
~~~

브라우저에서 http://127.0.0.1:8000 을 열면 초안까지 볼 수 있다. 확인이 끝나면 Ctrl+C로 종료하고, 발행할 원고만 content/posts로 옮긴다.

~~~bash
bash scripts/blog.sh check
git status --short
~~~

검사가 끝나면 변경한 파일을 확인하고 공개할 것만 골라서 올린다. 마지막으로 [GitHub Actions](https://github.com/bolero2/bolero2.github.io/actions)에서 배포가 끝난 다음 실제 주소를 열어본다.

처음에는 이력서에 적을 내용을 찾으려고 시작했다. 그런데 이 블로그를 만들면서 뭘 했는지도 나중에는 또 기억이 안 날 것 같다. 그래서 이것도 글로 남겨둔다.
