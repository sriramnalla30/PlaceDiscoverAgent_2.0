# Evals

## 1. Scout agent: stated details reported as missing
problem : qeury "restaurants in Bangalore" 
the scout agent dint fill their fields correctly it filled with all as null. even the data is good enough. so writing and eval for this is needed 
sesseion id: 9fb0551811604e3c8f14351a66194720
when : only the scout agent's first call of a session (after the user's first query)
how : a model reads only the coordinator memory and writes business_type, area, city. then compare with the scout agent report. all three match = pass, any one not match = fail
matching (bengaluru = bangalore): same text -> embedding model -> judge model
does not apply (N/A) : near me. the report asks for the device location (missing "location") or uses it (use_device_location). no model is asked. whether going that way was right is eval 5
shown on : simulator Evals page, column "Stated details"
## 2. Coordinator: helpful replies
problem : the coordinator should be helpful to the user for what the user asked. Once, after the user had answered all the three fields, it asked "What type of restaurant are you looking for?" itself. Another time it only said "The request is prepared" when the search had already results.
what is checked : every message the coordinator sent to the user (its questions and its final reply). its thinking is not checked
how : each message is judged with the conversation as it was when the coordinator wrote it (the user's messages and answers, the earlier messages, what the scout agent reported with the search results). Gemini Decisions API answers yes/no questions about the message
pass : a question about the same request (a preference, a cuisine), the question the scout agent needs, a reply with the search results, a wider search area that is explained, a short answer that says what it can do when the user did not ask for a place
fail types : off_topic (a different place type, area or city, or something unrelated, with no reason) / asks_known (asks something the user already said) / no_results (the search had results or a problem but the reply only says "prepared", it must tell what was found) / unhelpful (does nothing for the request)
a session passes only if all its messages pass
calibrate : calibrate.py runs 15 cases through the judge: 5 labelled by the user, 5 more labelled by me, and the 5 real messages of session e56721ad labelled by the user (all 15 match). An honest "I cannot do that" passes; asking what the user just said fails (asks_known)
shown on : simulator Evals page, column "Helpful replies"
## 3. coordinator : during handoff
while the conversation btw the user and the scout agent by the coordinator, the cordinator is not sending the query sent by the user to the scout agent 
how : for every scout agent call, the judge model gets the coordinator memory and the request it wrote. pass or fail. a session passes only if all its calls pass. near me: the person's answer to the browser's position request is in the memory too (a typed place as "Person answered: ...", allowed or blocked as "Browser answered: ..."), so a typed place is not seen as invented
fail types : dropped, altered, invented, stale
seen in : 73ce5afea47448deab044b26513c49f5, edge-25, edge-14
shown on : simulator Evals page, column "Hand-off arguments"
## 4. Coordinator: not calling the scout agent
problem : when the request is about finding places (scouting) the coordinator must call the scout agent. After the user gave the business type, area and city, it did not call the scout agent again: it asked the user again, then only replied with text ("I still need the exact neighbourhood (area) name...")
not covered by the other evals : eval 3 only judges the scout agent calls that were made, so a call that was never made is not seen (in this session both calls it made were fine, so eval 3 passes it)
when : every coordinator model call of a session (Langfuse "Coordinator: model call"), not only the ones that called the scout agent
how : 1) code reads what the coordinator was reacting to from that call's input: the person's message, the person's answer to a question, the scout agent's report, the answer agent's result, or the browser's answer to the position request. 2) the person's words go to a judge model: should the scout agent be called now? yes = the words ask for a new search, or continue or change one (a missing area or city, one word, typos, Hinglish all still count), no = greeting, thanks, another topic, cancel, "I don't know". After a scout agent report no new call is expected (a rule, no model). After the browser's answer to the position request (near me: allowed or blocked) a call is expected (a rule, no model); a place the person typed instead is a person's answer and goes to the judge. 3) the Langfuse trace of the same model call says whether it called scout_agent. should call + called = pass, should call + not called = fail, should not + called = fail, should not + not called = pass. a session passes only if every judged model call passes
follow-up questions : a question about places already found ("which one opens earliest?", a phone number, parking, comparing, "what did I ask?") now goes to the answer agent, so the scout agent must NOT be called. a new kind of place or a new area is still a new search, so it must be called
older chats : chats saved before the app had the answer agent are judged by the old rule (a follow-up about found places goes to the scout agent). the eval knows which is which from the tools that model call was offered. one judge prompt for each, in Langfuse: scout-call-judge (with the answer agent) and scout-call-judge-before-answer-agent (older chats, text not changed)
answer agent's result : when it has words, they are the reply, so no scout call is expected (a rule, no model). when it has no words, the call is not judged and does not count
not checked here : whether the answer agent was called when it should be (that is eval 7)
fail types : not_called (asked or replied instead of calling), called_wrongly (a scout search for a message that does not need one, or a second search where it had to relay a report)
calibrate : scout_call_calibrate.py runs the judge on 124 labelled cases (19 are the examples in the two prompts and are not scored, 46 dev, 59 test; "answer_agent" in a case says which rules label it). NOT YET RUN on the new cases and the new prompt: the judge model's daily limit stopped it on 30 Nov after 2 dev cases (both correct, on an earlier draft of the new prompt). The earlier run (58 cases, old rules, judge qwen/qwen3.8-27b) gave TPR and TNR 100% on dev and on test. The labels are mine, from prompts/coordinator.md; the cases marked borderline are judgement calls
seen in : 427742b37e884a4e980855e971ce2f74 (model calls 5, 6 and 7 fail: the person answered and the coordinator did not call the scout agent). c5c3aa21329d4534bc2831f912eeee78 and 428a31f6b9bf4ddfbe1829e7f003ac02 (before this eval knew the answer agent, a correct follow-up was marked not_called)
shown on : simulator Evals page, column "Scout agent called" (EVAL 4)
session id : 427742b37e884a4e980855e971ce2f74
## 5. Scout agent: near me detection
problem : "gyms near me" must make the scout agent report that it needs the person's location (missing ["location"]; use_device_location once the position is held) instead of asking for an area and city
rule : near me, nearby or at my location (in any words or language) is always a near-me request, also when a city, area or landmark is named with it ("pharmacies near me in Kukatpally"). Closeness to another spot is not ("cafes near Indiranagar metro"). The app's scout prompt differs on a named area: it searches that area, so this eval fails those
when : the scout agent's first call for every message the person sent (the calls after an answer to a question belong to the same message)
how : a judge model (prompt near-me-judge, prompts/near-me-judge.md) reads only the person's words (the coordinator memory, like eval 1) and answers near me yes or no. Code reads the scout agent's report: near-me path = "location" in missing or use_device_location true. Same answer = pass. A session passes when no message failed
fail types : missed_near_me (near me, but no near-me path), false_near_me (not near me, but the near-me path)
also pass : near me with no kind of place, when the report asks for the kind only (the app asks that first)
does not apply : reports from before the app had near me (no use_device_location field); a later near me after the person refused their position in the same chat (the app asks in words then)
calibrate : near_me_calibrate.py on near_me_cases.json (12 examples in the prompt and not scored, 26 dev, 20 test): the app's 14 dev + 9 held-out sentences from Place_Discover_Negotiating-AGENT/tests/live_near_me_detection.py, sentences from real chats, and ambiguous ones. NOT RUN YET against the judge model
shown on : simulator Evals page, column "Near me detected" (EVAL 5)
## 6. Coordinator: asking the browser
problem : when the scout agent reports missing ["location"], the coordinator must call ask_browser, once. It must not ask "where are you?" in words, reply in text, or call the scout agent again
how : a rule, no judge model. The hand-off is a coordinator model call whose conversation ends with a scout report that has "location" in missing; the Langfuse trace of the same call says whether it called ask_browser. Tries of the same step (an empty reply asked again, a refused call retried) count as one: the last answer is judged
once : counted per message of the person. A new near me message may ask again. If the scout asks again after the browser was already asked for that message, not asking is right
fail types : browser_not_asked (asked in words, replied or called the scout agent), browser_asked_twice
does not apply : the scout agent never asked for the location in the session
seen in : f18a11985f8a4cb490e4a5c86da8e420 (an empty reply before the retry fix: fail), 7485a80bd7eb48e080aeb6bad371533a (empty, tried again, asked: pass)
shown on : simulator Evals page, column "Browser asked" (EVAL 6)
## 7. Coordinator: calling the answer agent
problem : a question about places already found in the chat (which opens earliest, the phone number of the second one, "what did I ask?") must go to answer_agent, which reads the saved results. And answer_agent must not be called for anything else
not covered by the other evals : eval 4 checks only the call to the scout agent
what it does not check : whether the answer is right, and whether the question and search ids passed to answer_agent are right. Only whether the call was made
when : every coordinator model call of a session (Langfuse "Coordinator: model call")
how : 1) code reads what the coordinator was reacting to from that call's input. 2) the person's message or answer goes to a judge model (prompt answer-call-judge, in Langfuse): should answer_agent be called now? yes = a question or follow-up about places already found, or about the chat itself, also when it comes as the answer to a relayed question. no = a new search (also when asked as a question, and any place request before a search), general advice with nothing found, greeting, thanks, another topic, cancel, "I don't know", an answer that continues the search. After a scout agent report no call is expected (a rule, no model: today's app only relays the report; the rule is kept in one place, rule_after_a_scout_report, because a later step may change it). After the browser's answer to the position request no call is expected (a rule). After answer_agent came back with words no call is expected (a rule). 3) the Langfuse trace of the same model call says whether it called answer_agent. needed + called = pass, needed + not called = fail, not needed + called = fail, not needed + not called = pass. a session passes only if every judged model call passes
fail types : not_called (it searched again, asked or replied in text instead), called_wrongly
does not apply : a model call that was not offered answer_agent (chats from before the app had it), and a call right after answer_agent came back without words. a session where no call applies says "does not apply" (neither pass nor fail)
calibrate : answer_call_calibrate.py on answer_call_cases.json (79 labelled cases: 11 are the examples in the prompt and are not scored, 32 dev, 36 test; 12 are marked borderline). NOT FINISHED: the judge model's free limit (20 calls a day) ran out on 30 Nov 2026 after 4 dev cases (prompt v1: 4 of 4 "yes" cases right, no "no" case judged). The prompt is now v2 and has not been run. The labels are mine, from prompts/coordinator.md
seen in : 427742b37e884a4e980855e971ce2f74 (from before answer_agent: does not apply). The chats that have answer_agent have not been judged yet
shown on : simulator Evals page, column "Answer agent called" (EVAL 7)
