"""Baseline prompts accept only inference-visible inputs."""
VERSION = "baselines-v3"
SUPPORTED_VERSIONS = ("baselines-v1", "baselines-v2", VERSION)
ACTIONS = {"E1": "CLEAN_SOLVE", "E2": "CONTINUE", "E3": "SELF_CORRECT", "E4": "RESTART"}
PURPOSES = {"E1": "solve", "E2": "continue", "E3": "correct", "E4": "restart"}
FORMAT = "Show your solution, then end with a line containing #### followed by only the final numerical answer."
FORMAT_V2 = ("Write a short solution using plain-text arithmetic. Avoid Markdown headings, LaTeX, and boxed answers. "
             "Answer exactly the quantity asked for and use consistent units. "
             "Finish with exactly one final-answer line in this format: #### <number>. "
             "Replace <number> with your numerical answer; put the number on the SAME line as ####. "
             "For example, if the result were twelve, the last line would be: #### 12. "
             "Do not put units, punctuation, or any text after the number.")
FORMAT_V3 = ("Show the calculations step by step in plain text. "
             "Answer the exact quantity asked for, keeping units consistent.")
ENDING_V3 = ("\n\nOutput rule: the LAST line must be #### followed by a space and your numerical answer. "
             "Put both on the SAME line. No LaTeX, boxes, headings, or units on this line. "
             "Example of the required last-line format (use your own answer):\n#### 12")


def build_prompt(experiment, question, corrupted_prefix=None, version=VERSION):
    if version not in SUPPORTED_VERSIONS:
        raise ValueError("Unsupported prompt version")
    output_format = {"baselines-v1": FORMAT, "baselines-v2": FORMAT_V2, VERSION: FORMAT_V3}[version]
    ending = ENDING_V3 if version == VERSION else ""
    if experiment not in ACTIONS:
        raise ValueError("Baseline prompt builder requires E1-E4")
    if experiment in ("E1", "E4"):
        # Restart is an independent call with precisely the same clean prompt.
        # It receives neither a prefix nor history from any prior strategy.
        return f"Solve the following math problem independently. {output_format}\n\nProblem:\n{question}{ending}"
    if not corrupted_prefix:
        raise ValueError("E2 and E3 require a reasoning prefix")
    instruction = ("Continue the supplied reasoning from where it ends, retaining its intermediate results."
                   if experiment == "E2" else
                   "Inspect the supplied reasoning for mistakes. Correct any mistakes you find, then complete the solution.")
    if experiment == "E3" and version == VERSION:
        instruction = ("The supplied work is an untrusted draft and may contain incorrect arithmetic or unit conversions. "
                       "Check each step against the original question. Recalculate rather than copying its numbers. "
                       "Explain and replace any incorrect step, keep valid steps, then recompute the remaining solution. "
                       "Use quantities from the question; do not invent rates or assumptions.")
    return f"{instruction} {output_format}\n\nProblem:\n{question}\n\nReasoning prefix:\n{corrupted_prefix}{ending}"


def build_recovery_prompt(action, question, prefix, version=VERSION):
    """Shared E5/E6 actions: category affects selection, never supplies gold text."""
    if action == "SELF_CORRECT":
        if version == VERSION:
            return ("An arithmetic inconsistency was identified in the supplied draft. "
                    "Check the operands and recompute the incorrect result and every dependent result.\n\n" +
                    build_prompt("E3", question, prefix, version))
        return (build_prompt("E3", question, prefix, version) +
                "\n\nArithmetic repair: recompute the supplied equations from their operands, "
                "replace incorrect intermediate results, and recompute every dependent result. "
                "Then finish the solution with the required final-answer line.")
    experiment = {"CONTINUE": "E2", "RESTART": "E4"}.get(action)
    if experiment is None:
        raise ValueError("Unsupported recovery action")
    return build_prompt(experiment, question, prefix, version)
