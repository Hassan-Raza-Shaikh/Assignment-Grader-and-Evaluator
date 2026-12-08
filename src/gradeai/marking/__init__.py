"""VLM marking pipeline (DECISIONS D9): folder of handwritten scripts -> rubric-based marks -> Excel.

Modules: ingest (find + render pages), rubric (draft/structure rubric), grader (transcribe + grade),
consistency (cross-student checks), second_opinion (trained scorer), export (Excel), run (batch).
All model calls go to a local Ollama server; nothing leaves this computer.
"""
