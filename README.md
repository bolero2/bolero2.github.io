# [bolero2.github.io](https://bolero2.github.io/)

[웹 관리](https://bolero2.github.io/admin/)에서 글을 작성하거나 수정하고 삭제할 수 있습니다. master에 변경 사항을 저장하면 GitHub Actions가 빌드하고 검사를 통과한 결과를 Pages에 배포합니다.

로그인 복원을 선택하면 최초 로그인부터 1시간 동안 같은 탭에서 새로고침할 때 GitHub 계정과 쓰기 권한을 다시 확인합니다. 암호화된 토큰은 세션 저장소에, 내보낼 수 없는 복호화 키는 IndexedDB에 보관합니다. 같은 출처에서 실행되는 스크립트는 두 저장소에 접근할 수 있습니다. 공용 기기에서는 복원을 해제하고 사용 후 로그아웃하세요. 로그아웃해도 암호화된 초안은 유지됩니다.

관리 화면은 bolero2 계정의 GitHub 사용자 ID와 저장소 권한을 확인한 뒤 열립니다. GitHub에서 fine-grained personal access token을 만들 때 bolero2.github.io만 선택하고 Contents에 Read and write 권한을 부여합니다. 복원 옵션을 끄면 토큰은 탭 메모리에서만 사용합니다.

초안은 같은 브라우저에 암호화해 저장합니다. 토큰을 교체하거나 브라우저 데이터를 지우기 전에 초안을 파일로 백업하세요. 백업 파일은 평문입니다. 발행한 글과 이미지는 공개 저장소의 Git 기록에 남습니다.

- [홈 설정](content/settings.json)에서 제목과 첫 화면 문구를 바꿉니다.
- [소개](content/about.md), [프로필](content/profile.md), [프로젝트](content/projects.md)는 Markdown으로 관리합니다.
- 새 글은 `content/posts/글주소.md`에 작성합니다. 첫 줄은 글 정보이며 아래부터 Markdown 본문입니다. 파일명에는 영문 소문자, 숫자와 하이픈을 사용합니다.
- 이전한 글은 `content/articles/` 안에서 첫 줄은 같은 형식으로, 그 아래는 HTML로 관리합니다. `path`가 있는 경우 유지해야 기존 링크가 작동합니다.
- 이미지는 `content/media/`에 넣고 `![그림 설명](/media/example.png)`로 참조합니다.

```json
{"title":"글 제목","date":"2026-12-21","category":"Dev","topic":"백엔드","series":"시리즈 이름","order":1}
```

대분류는 ML, Systems, Dev, Agents 중 하나입니다. topic에는 중분류 하나만 적습니다. 연재 글에는 같은 series 이름과 읽을 순서를 정하는 order를 지정합니다. 순번은 1 이상의 정수이며 같은 시리즈에서 중복할 수 없습니다. 판본이 여러 개인 경우 한 판본에만 시리즈를 지정하면 다른 판본도 같은 목차를 사용합니다. 단편은 두 필드를 생략합니다. 웹 편집기에서 순서를 비워 두면 해당 시리즈 끝에 추가합니다.

## Agent로 글 관리하기

[블로그 운영법](content/posts/blog-operations.md)은 상단 메뉴와 글 목록에서 같은 글을 가리킵니다. 경로를 변경할 때는 build.py의 메뉴 링크도 함께 수정하세요.

저장소 루트에서 `bash scripts/blog.sh sync`로 원격 변경을 반영합니다. Codex는 AGENTS.md, Claude Code는 CLAUDE.md, Qwen Code는 QWEN.md로 시작합니다. 공통 절차는 [.agents/skills/blog-maintain/SKILL.md](.agents/skills/blog-maintain/SKILL.md)에 있습니다.

## 로컬 검토

```sh
uv run build.py --preview
uv run check.py --preview
python3 -m http.server 8000 --bind 127.0.0.1 --directory preview
```

공개 저장소입니다. 사내 자료와 비공개 메모는 저장소 밖에서 관리합니다. 공개 전 초안은 로컬의 content/drafts에 두고, 공개할 파일만 content/posts로 이동합니다. 공개한 글을 삭제해도 이전 커밋에는 남습니다.

## Codex와 Claude Code에서 관리하기

저장소 루트에서 세션을 시작합니다. Codex는 `$blog-maintain`, Claude Code는 `/blog-maintain`으로 호출합니다. 두 도구 모두 `blog-manager` 에이전트에게 작업을 요청할 수 있습니다. 공통 지침은 [AGENTS.md](AGENTS.md)와 [관리 스킬](.agents/skills/blog-maintain/SKILL.md)에서 관리합니다.

```sh
bash scripts/blog.sh sync
bash scripts/blog.sh preview
bash scripts/blog.sh check
```

sync는 원격을 조회하고 깨끗한 master에서만 fast-forward합니다. 작업 중인 파일을 덮어쓰지 않습니다. 위 명령은 커밋하거나 배포하지 않습니다.

## Mermaid 다이어그램

새 글의 Markdown 본문에서 물결표 또는 백틱 세 개 뒤에 mermaid를 적습니다. 관리 화면 미리보기와 게시글에서 같은 엔진을 사용합니다.

````markdown
~~~mermaid
flowchart TD
    accTitle: 파일 등록 절차
    A[전송] --> B[저장]
    B --> C[등록]
~~~

~~~mermaid
sequenceDiagram
    accTitle: 등록 요청과 응답
    Client->>Server: 등록 요청
    Server-->>Client: 처리 결과
~~~
````

다이어그램을 누르면 확대됩니다. 문법 오류나 로딩 실패 시 원문을 확인할 수 있습니다. HTML 이관 글에서는 pre 아래 code에 language-mermaid 클래스를 사용하고 HTML 특수 문자를 이스케이프합니다.

렌더러는 npm mermaid@13.0.0의 dist/mermaid.min.js와 LICENSE를 site/diagrams에 보관합니다. 원문은 같은 사이트의 샌드박스에서 처리하며, 외부 렌더링 서버로 전송하지 않습니다.
