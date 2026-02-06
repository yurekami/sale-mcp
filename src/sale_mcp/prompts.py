"""Prompt templates for the SALE auction system.

All LLM prompts used for strategy generation, jury scoring,
and memory-based refinement are defined here.
"""

STRATEGY_PROMPT = """\
You are an AI agent tasked with creating a strategic plan to solve the following task.

## Task
{task_description}

{context_section}

## Instructions
Write a concise, actionable strategic plan for solving this task. Your plan should include:
1. Key steps to solve the task (numbered)
2. Tools or approaches you would use
3. Potential challenges and how to handle them
4. Expected output format

Be specific and practical. Avoid vague generalizations.
Keep your plan concise - focus on the most important steps.

## Strategic Plan
"""

JURY_PROMPT = """\
You are evaluating a strategic plan proposed by an AI agent for a task.

## Task
{task_description}

## Strategy to Evaluate
{strategy_text}

## Evaluation Criteria
Score this strategy from 1-10 based on:
- **Feasibility** (1-10): Can this plan realistically solve the task?
- **Completeness** (1-10): Does it cover all important aspects?
- **Efficiency** (1-10): Is it concise without unnecessary steps?
- **Clarity** (1-10): Is the plan clearly structured and actionable?

Provide a single overall score (1-10) that weighs all criteria.

## Response Format
Respond with ONLY a JSON object:
{{"score": <number 1-10>, "reasoning": "<brief 1-2 sentence justification>"}}
"""

REFINEMENT_PROMPT = """\
You are an AI agent revising your strategic plan based on lessons from similar past tasks.

## Current Task
{task_description}

## Your Original Strategy
{original_strategy}

## Lessons from Similar Past Tasks
Below are examples of winning and losing strategies from similar past tasks.
Learn from what worked and what didn't.

{memory_examples}

## Instructions
Revise your strategy incorporating lessons from past successes and failures:
- Adopt patterns from WINNING strategies that are relevant
- Avoid patterns from LOSING strategies
- Keep your revised plan concise and actionable
- Focus on concrete improvements, not generic changes

## Revised Strategic Plan
"""

MEMORY_EXAMPLE_TEMPLATE = """\
### Past Task: {past_task}
**LOSING strategy (did not win auction):**
{losing_strategy}

**WINNING strategy (won the auction):**
{winning_strategy}
---
"""


def format_strategy_prompt(task_description: str, context: str = "") -> str:
    """Format the strategy generation prompt."""
    context_section = f"## Additional Context\n{context}" if context else ""
    return STRATEGY_PROMPT.format(
        task_description=task_description,
        context_section=context_section,
    )


def format_jury_prompt(task_description: str, strategy_text: str) -> str:
    """Format the jury scoring prompt."""
    return JURY_PROMPT.format(
        task_description=task_description,
        strategy_text=strategy_text,
    )


def format_refinement_prompt(
    task_description: str,
    original_strategy: str,
    memory_examples: list[dict],
) -> str:
    """Format the refinement prompt with contrastive memory examples.

    Args:
        task_description: Current task description.
        original_strategy: Agent's original strategy to refine.
        memory_examples: List of dicts with keys: past_task, losing_strategy, winning_strategy.
    """
    examples_text = "\n".join(
        MEMORY_EXAMPLE_TEMPLATE.format(**ex)
        for ex in memory_examples
    )
    if not examples_text:
        examples_text = "(No similar past tasks found in memory.)"

    return REFINEMENT_PROMPT.format(
        task_description=task_description,
        original_strategy=original_strategy,
        memory_examples=examples_text,
    )
