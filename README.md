# [bolero2.github.io](https://bolero2.github.io/)

[웹 관리](https://bolero2.github.io/admin/)에서 글을 작성하거나 수정하고 삭제할 수 있습니다. GitHub 편집기에서 master에 변경 사항을 저장하면 GitHub Actions가 빌드하고 검사를 통과한 결과를 Pages에 배포합니다.

- [홈 설정](content/settings.json)에서 제목과 첫 화면 문구를 바꿉니다.
- [소개](content/about.md), [프로필](content/profile.md), [프로젝트](content/projects.md)는 Markdown으로 관리합니다.
- 새 글은 `content/posts/글주소.md`에 작성합니다. 첫 줄은 글 정보이며 아래부터 Markdown 본문입니다. 파일명에는 영문 소문자, 숫자와 하이픈을 사용합니다.
- 이전한 글은 `content/articles/` 안에서 첫 줄은 같은 형식으로, 그 아래는 HTML로 관리합니다. `path`가 있는 경우 유지해야 기존 링크가 작동합니다.
- 이미지는 `content/media/`에 넣고 `![그림 설명](/media/example.png)`로 참조합니다.

```json
{"title":"글 제목","date":"2026-12-21","category":"Dev","topic":"백엔드/API 설계","series":"시리즈 이름","order":1}
```

대분류는 ML, Systems, Dev, Agents 중 하나입니다. topic은 중분류와 소분류를 슬래시로 구분합니다. 단편은 series와 order를 생략합니다.

## 로컬 검토

```sh
uv run build.py --preview
uv run check.py --preview
python3 -m http.server 8000 --bind 127.0.0.1 --directory preview
```

공개 저장소입니다. 사내 자료와 비공개 메모는 저장소 밖에서 관리합니다. 공개 전 초안은 로컬의 content/drafts에 두고, 공개할 파일만 content/posts로 이동합니다. 공개한 글을 삭제해도 이전 커밋에는 남습니다.
