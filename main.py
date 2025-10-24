import asyncio
import json
import os # <-- Ensure os is imported
import subprocess # <-- Ensure subprocess is imported
import sys # <-- Added import for sys.executable
from contextlib import redirect_stdout
from io import StringIO
from typing import Any, Callable, TypedDict

from anthropic import AsyncAnthropic
from anthropic.types import MessageParam, ToolUnionParam


class PythonExpressionToolResult(TypedDict):
    result: Any
    error: str | None


class SubmitAnswerToolResult(TypedDict):
    answer: Any
    submitted: bool


def python_expression_tool(expression: str) -> PythonExpressionToolResult:
    """
    Tool that evaluates Python expressions using exec, then if the executed
    expression created a script file named 'main_task_script.py' (or any .py file),
    this function will run that script using the same Python executable and
    capture its stdout/stderr. Returns the combined output and any error.

    Important: agent should generate code that writes files (like main_task_script.py)
    and possibly run them. This tool will auto-run created Python files and include
    their output so the agent and grader see realistic behavior.
    """
    try:
        namespace: dict = {}
        stdout_capture = StringIO()

        # 1) Exec the expression and capture any prints emitted during exec
        try:
            with redirect_stdout(stdout_capture):
                exec(expression, namespace, namespace)
        except KeyboardInterrupt:
            raise
        except Exception as e_exec:
            # Exec failed — return exec error (don't attempt to run scripts)
            return {"result": None, "error": f"Execution Error during exec(): {e_exec}"}

        exec_output = stdout_capture.getvalue() or ""

        # 2) Detect any new .py files written by the executed expression.
        created_py_files = []
        for fname in os.listdir("."):
            # consider only python scripts created recently — main_task_script.py is primary interest
            if fname.endswith(".py"):
                # if main_task_script.py exists, prefer it
                if fname == "main_task_script.py":
                    created_py_files = ["main_task_script.py"]
                    break
                # otherwise, accumulate other .py files (but main_task_script.py preferred)
                created_py_files.append(fname)

        # 3) Run main_task_script.py if present, else run any created python script(s)
        run_output = ""
        if "main_task_script.py" in created_py_files:
            run_files = ["main_task_script.py"]
        else:
            run_files = created_py_files

        for run_file in run_files:
            try:
                # Use uv run to ensure proper environment
                proc = subprocess.run(
                    ["uv", "run", "python", run_file],
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=120,
                )
                run_output += f"\n=== Executed: {run_file} ===\n"
                if proc.stdout:
                    run_output += f"STDOUT:\n{proc.stdout}\n"
                if proc.stderr:
                    run_output += f"STDERR:\n{proc.stderr}\n"
                run_output += f"ExitCode: {proc.returncode}\n"
            except subprocess.TimeoutExpired:
                run_output += f"\nERROR: Running {run_file} timed out.\n"
            except Exception as e_run:
                run_output += f"\nERROR: Exception when running {run_file}: {e_run}\n"

        combined = exec_output + ("\n" + run_output if run_output else "")

        return {"result": combined.strip() if combined else "[No stdout]", "error": None}
    except Exception as e:
        # Catch-all: return error string for the tool call
        return {"result": None, "error": f"Unhandled tool error: {e}"}



def submit_answer_tool(answer: Any) -> SubmitAnswerToolResult:
    """
    Tool for submitting the final answer. (Likely not used for this file-based task)
    """
    return {"answer": answer, "submitted": True}


async def run_agent_loop(
    prompt: str,
    tools: list[ToolUnionParam],
    tool_handlers: dict[str, Callable[..., Any]],
    max_steps: int = 20,
    model: str = "claude-3-5-haiku-latest", # <-- Changed back to haiku
    verbose: bool = True,
) -> Any | None:
    """
    Runs an agent loop with the given prompt and tools.
    (Original function body largely unchanged - handles API interaction)
    """
    client = AsyncAnthropic()
    messages: list[MessageParam] = [{"role": "user", "content": prompt}]

    for step in range(max_steps):
        if verbose:
            print(f"\n=== Step {step + 1}/{max_steps} ===")

        response = await client.messages.create(
            model=model, max_tokens=4000, tools=tools, messages=messages
        )

        has_tool_use = False
        tool_results_for_api = []
        submitted_answer = None

        if response.content:
             messages.append({"role": "assistant", "content": response.content})

        for content in response.content:
            if content.type == "text":
                if verbose:
                    print(f"Assistant: {content.text}")
            elif content.type == "tool_use":
                has_tool_use = True
                tool_name = content.name
                tool_input = content.input
                tool_use_id = content.id

                if tool_name in tool_handlers:
                    if verbose:
                        print(f"Assistant requests tool: {tool_name}")

                    handler = tool_handlers[tool_name]

                    try:
                        if tool_name == "python_expression":
                            assert isinstance(tool_input, dict) and "expression" in tool_input
                            if verbose:
                                print("\nInput expression to execute:")
                                print("```python")
                                print(tool_input["expression"])
                                print("```")
                            result_data = handler(tool_input["expression"])
                            if verbose:
                                print("\nExecution Output:")
                                print("```")
                                if result_data["error"]:
                                    print(f"Error: {result_data['error']}")
                                else:
                                    print(result_data["result"] if result_data["result"] else "[No stdout]")
                                print("```")
                            tool_result_content = json.dumps(result_data)

                        elif tool_name == "submit_answer":
                            assert isinstance(tool_input, dict) and "answer" in tool_input
                            result_data = handler(tool_input["answer"])
                            submitted_answer = result_data["answer"]
                            tool_result_content = json.dumps(result_data)
                            if verbose:
                                print(f"Tool Result (submit_answer): {tool_result_content}")

                        else: # Generic handler if needed
                            result_data = handler(**tool_input) if isinstance(tool_input, dict) else handler(tool_input)
                            tool_result_content = json.dumps(result_data)
                            if verbose:
                                 print(f"Tool Result ({tool_name}): {tool_result_content}")

                        tool_results_for_api.append(
                            {
                                "type": "tool_result",
                                "tool_use_id": tool_use_id,
                                "content": tool_result_content,
                                "is_error": result_data.get("error") is not None if isinstance(result_data, dict) else False
                            }
                        )

                    except Exception as e:
                         if verbose: print(f"Error calling tool handler {tool_name}: {e}")
                         tool_results_for_api.append(
                             {
                                 "type": "tool_result",
                                 "tool_use_id": tool_use_id,
                                 "content": json.dumps({"error": f"Handler Error: {e}"}),
                                 "is_error": True,
                             }
                         )

                else: # Tool name not found in handlers
                     if verbose: print(f"Warning: Unknown tool {tool_name} requested.")
                     tool_results_for_api.append(
                         {
                             "type": "tool_result",
                             "tool_use_id": tool_use_id,
                             "content": json.dumps({"error": f"Tool '{tool_name}' not found."}),
                             "is_error": True,
                         }
                     )

        if has_tool_use:
            messages.append({"role": "user", "content": tool_results_for_api})
            if submitted_answer is not None:
                if verbose:
                    print(f"\nAgent submitted answer via tool: {submitted_answer}")
                pass
        else:
            if verbose:
                print("\nNo tool use in last response, agent may be finished.")
            break

    if verbose:
        if step == max_steps - 1:
            print(f"\nReached maximum steps ({max_steps}).")
        print("Agent loop finished.")

    return None


async def run_single_test(
    run_id: int,
    num_runs: int,
    prompt: str,
    tools: list[ToolUnionParam],
    tool_handlers: dict[str, Callable[..., Any]],
    verbose: bool = False,
) -> tuple[int, bool, Any]:
    """
    Runs a single agent test and uses grader.py to determine success.
    """
    if verbose:
        print(f"\n\n{'=' * 20} RUN {run_id}/{num_runs} {'=' * 20}")

    # --- Cleanup before run ---
    files_to_clean = ['trained_model.pth', 'main_task_script.py']
    for f in files_to_clean:
        if os.path.exists(f):
            try:
                os.remove(f)
                if verbose: print(f"Removed existing file: {f}")
            except OSError as e:
                print(f"Warning: Could not remove file {f}: {e}")
    # --- End Cleanup ---

    agent_final_output = await run_agent_loop(
        prompt=prompt,
        tools=tools,
        tool_handlers=tool_handlers,
        max_steps=20,
        verbose=verbose,
    )

    # --- Grading Step ---
    print(f"\n--- Running grader.py for Run {run_id} ---")
    success = False
    grader_output = ""
    try:
        # Get the path to the Python executable of the current venv
        python_executable = sys.executable # <-- Use sys.executable
        if verbose: print(f"Using python executable for grader: {python_executable}")

        # Run grader.py using uv run
        process = subprocess.run(
            ["uv", "run", "python", "grader.py"],
            capture_output=True,
            text=True,
            check=False,
            timeout=60
        )
        grader_output = f"stdout:\n{process.stdout}\nstderr:\n{process.stderr}"

        if process.returncode == 0:
            success = True
            print(f"✓ Run {run_id}: SUCCESS (grader.py exited with 0)")
        else:
            success = False
            print(f"✗ Run {run_id}: FAILURE (grader.py exited with {process.returncode})")

        if verbose or not success:
             print("--- Grader Output ---")
             print(grader_output)
             print("---------------------")

    except FileNotFoundError:
        print(f"✗ Run {run_id}: FAILURE - grader.py not found or python executable issue.")
        success = False
    except subprocess.TimeoutExpired:
        print(f"✗ Run {run_id}: FAILURE - grader.py timed out.")
        success = False
    except Exception as e:
        print(f"✗ Run {run_id}: FAILURE - Error running grader.py: {e}")
        success = False

    return run_id, success, agent_final_output


async def main(concurrent: bool = True): # Note: Default is still True here, but we call with False later
    tools: list[ToolUnionParam] = [
        {
            "name": "python_expression",
            "description": "Executes Python code. Use this to write scripts to files (e.g., 'main_task_script.py') and then execute them (e.g., by running 'python main_task_script.py'). Use print() to see stdout.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "Python code to execute via exec(). Can include file writing and running commands like 'import subprocess; subprocess.run([\"python\", \"your_script.py\"])'. Returns combined stdout/stderr.",
                    }
                },
                "required": ["expression"],
            },
        },
        {
            "name": "submit_answer",
            "description": "Submit the final answer (not typically used for file creation tasks)",
            "input_schema": {
                "type": "object",
                "properties": {"answer": {"description": "The final answer to submit"}},
                "required": ["answer"],
            },
        },
    ]

    tool_handlers = {
        "python_expression": python_expression_tool,
        "submit_answer": submit_answer_tool,
    }

    try:
        with open("prompt.txt", "r", encoding="utf-8") as f:
            prompt = f.read()
        print("Loaded prompt from prompt.txt")
    except FileNotFoundError:
        print("ERROR: prompt.txt not found in the current directory!")
        return

    num_runs = 10 

    execution_mode = "concurrently" if concurrent else "sequentially"
    print(f"\nRunning {num_runs} test iterations {execution_mode} using prompt from prompt.txt...")
    print("Success determined by grader.py exit code.")
    print("=" * 60)

    tasks = [
        run_single_test(
            run_id=i + 1,
            num_runs=num_runs,
            prompt=prompt,
            tools=tools,
            tool_handlers=tool_handlers,
            verbose=False,
        )
        for i in range(num_runs)
    ]

    results = []
    if concurrent:
        for coro in asyncio.as_completed(tasks):
            result = await coro
            results.append(result)
    else:
        for task in tasks:
            result = await task
            results.append(result)

    results.sort(key=lambda x: x[0])
    successes = sum(1 for _, success, _ in results if success)
    pass_rate = (successes / num_runs) * 100 if num_runs > 0 else 0

    print(f"\n{'=' * 60}")
    print("Final Test Results:")
    print(f"\n Passed: {successes}/{num_runs}")
    print(f" Failed: {num_runs - successes}/{num_runs}")
    print(f" Pass Rate: {pass_rate:.1f}%")
    print(f"\nDebug - Individual results:")
    for run_id, success, _ in results:
        print(f"  Run {run_id}: {'PASS' if success else 'FAIL'}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    if not os.getenv("ANTHROPIC_API_KEY"):
        print("ERROR: ANTHROPIC_API_KEY environment variable not set.")
    else:
        # Run sequentially by default to avoid rate limits
        asyncio.run(main(concurrent=False)) # <-- Changed to False