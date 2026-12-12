"""Frozen budgets and short-answer vocabulary shared by the runners and auditor."""

SHORT = ((6, 240), (10, 350), (15, 500), (20, 650))
LONG = ((10, 350), (16, 550), (24, 800), (32, 1050))


def budget(steps, decisions, physics):
    spent = tokens = count = 0
    success = False
    for step in steps[:decisions]:
        if spent >= physics:
            break
        spent += step.get("native_steps", 0)
        tokens += step["generated"]
        count += 1
        success = step.get("success", False) and spent <= physics
    return dict(success=success, decisions=count, native=min(spent, physics), generated=tokens)


NAME = "reflect_clevr"
VOCAB = set(
    "yes no large small metal rubber cube cylinder sphere gray red blue green brown purple cyan yellow".split()
) | {str(i) for i in range(11)}
