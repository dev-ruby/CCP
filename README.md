# 실행 방법
PowerShell에서 이 디렉토리를 열고, 처음 한 번 uv로 가상환경과 패키지를 설치

~~~powershell
uv sync --locked
uv run .\P3\main.py
~~~

Polynomial LR, Ridge, Lasso, Elastic Net의 테스트 R² 그래프
| α 범위 | 파일명 |
| --- | --- |
| 0.1–1000 | `result_alpha_0p1-1000.png` |
| 0.1–10 | `result_alpha_0p1-10.png` |
| 0.1–1 | `result_alpha_0p1-1.png` |
