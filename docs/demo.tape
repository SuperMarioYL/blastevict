# blastevict demo tape — 10-minute happy path rendered to assets/demo.gif
# Re-render on demand: workflow "demo" (workflow_dispatch only).
# The committed assets/demo.cast is the source-of-truth asciinema recording;
# this GIF is a refreshable visual companion.
Output assets/demo.gif
Set FontSize 14
Set Width 1200
Set Height 620
Set Padding 20

Type "blastevict analyze examples/sample_session.jsonl"
Enter
Sleep 3
