"""Efficiency strategy 2: knowledge distillation.

Teacher: best trained grader. Student: smaller encoder (e.g. fewer layers).
Loss: alpha * CE(student, labels) + (1 - alpha) * T^2 * KL(student/T || teacher/T).

TODO (Phase 4).
"""
