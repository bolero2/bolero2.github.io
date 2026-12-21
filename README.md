# [bolero2.github.io](https://bolero2.github.io/)

새 글은 `content/posts/글주소.md`에 작성한다. 첫 줄에 아래처럼 메타데이터를 쓰고 다음 줄부터 Markdown으로 본문을 쓴다.

```json
{"title":"글 제목","date":"2026-12-21","category":"Dev","series":"시리즈 이름","order":1}
```

분류는 ML, Papers, Systems, Dev, Agents 중 하나다. 단편은 series와 order를 생략한다.
그림은 `content/media/`에 넣고 `/media/파일명.png`로 참조한다. 이전한 글은 `content/articles/`에 HTML로 보존한다.

```sh
uv run build.py --preview
python3 -m http.server 8000 --bind 127.0.0.1 --directory preview
```

검토가 끝나면 `uv run build.py`로 docs를 다시 생성한다. GitHub Pages는 master 브랜치의 docs를 서비스한다. 생성물은 직접 편집하지 않는다.

이 저장소는 공개되어 있다. 비공개 원자료와 업무 기록은 저장소 밖에 둔다. 초안 경로인 content/drafts와 preview는 Git에서 제외하며 로컬 미리보기에만 포함한다.
