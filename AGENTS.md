# kslej.archive 공동 작업 규칙

이 저장소의 글·설정·프로필·이관·검수·배포 작업에는 [.agents/skills/blog-maintain/SKILL.md](.agents/skills/blog-maintain/SKILL.md)를 읽고 적용한다. Codex, Claude Code, Qwen Code의 공통 기준이다. 전용 에이전트가 없는 도구에서도 같은 절차를 직접 수행한다.

- 새 작업은 저장소 루트에서 `bash scripts/blog.sh sync`로 시작한다. 변경 중인 세션은 HEAD와 변경 파일부터 확인한다. 다른 도구나 GitHub 웹 편집기에서 반영한 내용을 덮어쓰지 않는다.
- 공개 저장소다. 사내 링크, 원자료, 개인 메모, 실제 운영값과 비밀은 커밋하지 않는다. 공개가 어려운 자료는 저장소 밖에 둔다.
- 글은 원문을 기준으로 검토한다. 원문이 비었거나 확인되지 않으면 추측해서 채우지 않는다. 게시·삭제는 사용자 요청 범위에서만 수행한다.
- 완료 전 `bash scripts/blog.sh check`를 실행한다. 변경 경로, 대조한 원문 범위, 남은 검증, 로컬 변경과 실제 배포 여부를 구분해 한국어로 인계한다.
