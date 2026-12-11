# Bugs fixed in agent_utils.py

The helper code from the previous developer had 6 bugs. Two of them crashed with an error and four gave
wrong results without any error. Each bug has its own test in `tests/test_agent.py` (`test_bug1...` to
`test_bug6...`). Every test failed before the fix and passed after it.

I used an AI assistant (Claude) to find and fix these bugs. The last column shows the test result that proved each one.

| # | Function | What goes wrong | Cause in the code | Fix | How I found it |
|---|---|---|---|---|---|
| 1 | `parse_tool_call` | Crashes when the arguments are a nested object | `text.find("}")` stops at the first `}`, which closes only the inner object, so the JSON is cut off | Read one complete object with `json.JSONDecoder().raw_decode()` | With Claude: the test with the KTS1004 example crashed with `JSONDecodeError` at char 58, the place where the text was cut |
| 2 | `trim_history` | The system message is lost in a long chat | `messages[-max_messages:]` keeps only the newest messages | Always keep `messages[0]`, then add the newest `max_messages - 1` messages | With Claude: the test expected `S, m7, m8, m9` and got `m6, m7, m8, m9` |
| 3 | `should_stop` | Crashes when the response has no `tool_calls` key | `response["tool_calls"]` needs the key to be there | Use `response.get("tool_calls")` | With Claude: the test with `{"content": "Hi"}` crashed with `KeyError: 'tool_calls'` |
| 4 | `should_stop` | The agent runs one step more than the limit | `step > max_steps` is False when step equals the limit | Changed `>` to `>=` | The starter test `test_should_stop_at_max_steps` failed: step 6 of 6 gave `False` instead of `True` |
| 5 | `is_repeated_call` | Looking up two different orders is reported as a repeated call | Only the tool names are compared | Compare the arguments too | With Claude: the test with KTS1004 and KTS1013 expected `False` and got `True` |
| 6 | `estimate_tokens` | The token count is too low | `len(text) // 4` rounds down | `(len(text) + 3) // 4` rounds up, and empty text is still 0 | With Claude: the test expected 2 tokens for `"abcde"`, but 5 // 4 gives 1 |

`redact_phone` was tested too. It gave the correct result, so it was not changed.
