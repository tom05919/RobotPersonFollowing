# Talking robot: design and build steps

Branch `w14-talking-robot`. Ty asked for it on 2026-12-11.

## What people see

Someone says "follow the person in the red shirt". The robot picks that person
out, follows them, and talks to them as if it were alive and a bit too
interested. They can answer, and it keeps the conversation going while it
follows. Anyone can say "stop".

Everything runs on the Jetson. No cloud, and no audio is saved.

This adds a language model to a project whose plan says "there's no LLM or
vision-language-action model". The model never drives: it talks, and at most
it names a shirt colour from a fixed list.

## How it fits what's there

```
microphone -> voice.py (its own process) -> speaker
                 |  POST /voice/follow {colour, side}, POST /stop
                 |  GET /voice/facts
              follow_person.py --voice   (camera, YOLO, OSNet, TargetLock, drive)
```

- **Two processes.** Balance runs on the STM32 and following in
  `follow_person.py`. If the voice program crashes or stalls, both carry on.
- **Colour only picks.** `TargetLock` keeps people by OSNet looks alone (Tom,
  2026-12-11). Shirt colour chooses who to lock onto, once, in place of the
  click. After that nothing uses colour.
- **Without `--voice` nothing changes:** no new endpoints, same 0.5 m gap.

## Decisions

| Question | Decision | Why |
|---|---|---|
| Speech in and out | `sherpa-onnx` 2.0.4 (Apache-2.0): voice detection, speech to text, stop word, text to speech | One package, ready-built for the Mac and the Jetson (Python 3.12, aarch64) |
| Sound card | `miniaudio` 1.73 (MIT) | Ready-built for both, so no `sudo apt` on the Jetson |
| Language model | A 1-2 B model in `llama-server`, over HTTP | Runs in its own process. `--llm` can point at a laptop instead |
| Who decides to move | Word rules first. The model is asked only when the words sound like a command and the rules can't read it, and its answer must fit a fixed JSON schema | A chatty model can't invent a movement |
| "Stop" | A keyword spotter that listens all the time, also while the robot talks. The transcript is checked too | It doesn't wait for the sentence to end, or for the language model |
| Hearing itself | Speech heard while it talks, and for 0.25 s after, is dropped. The stop word isn't, so the robot never says it: its replies are reworded | No echo cancellation on the $8 sound board |
| Follow gap | 1.0 m with `--voice` (`--follow-distance` changes it) | At 0.5 m the camera sees only legs (computed from the placeholder camera height and tilt) |

## Picking by shirt (`shirts.py`)

- **Where the shirt is:** the middle of the box, 20-48% of the way down, when
  the whole person is in the picture. When their head is cut off but their
  feet aren't, the rows where a body 0.95-1.35 m up would be at their
  distance. Feet cut off too: no reading.
- **What colour it is:** each pixel gets one of 11 names from its hue,
  saturation and brightness. A reading is the share of pixels per name.
- **Votes:** the average of a track's last 8 readings, once it has 3.
- **Match:** a colour covering at least 35% of the shirt. If two people match
  and neither leads by 20 points, the robot asks "left or right?".
- **"Follow me":** the nearest person.

Answers are codes, so the voice program chooses the words: `nobody`,
`no_match`, `several`, `unclear` (their shirt isn't in view: step back),
`page_closed`, `no_robot`, `latched`.

## Safety

- **The page must be open.** `Follow` still turns off 3 s after the page's
  last `/status` poll, because the page has the Stop button. A spoken "follow"
  is refused when no page is open. `/voice/facts` doesn't count as a poll.
- **`/stop` is the page's own stop.** Same code, same robot commands.
- **If the language model is down,** commands and "stop" still work, and the
  robot says lines written in advance.
- **What it says to strangers:** eerie and curious. No threats, nothing
  sexual, no insults, nothing about anyone's body, race, religion or health.
  It drops the act if someone sounds really upset. Replies are cut at 45
  words.

## Files

| File | What it does |
|---|---|
| `jetson/shirts.py` | Shirt colours per box, votes per track, who matches |
| `jetson/follow_person.py` | `--voice`, `--follow-distance`, `pick()`, `voice_follow()`, `voice_facts()`, the `/voice/` endpoints |
| `jetson/robot_client.py` | Talks to those endpoints |
| `jetson/voice_mind.py` | Commands from words, what's worth remarking on, the persona, the language model client |
| `jetson/voice_speech.py` | Ears (voice detection and speech to text), stop word, voice |
| `jetson/voice_audio.py` | Microphone, speaker, the eerie effect |
| `jetson/voice.py` | The program: puts them together |
| `sim/run_voice.py` | Spoken commands through real speech to text, into the follow app in the sim, with the sound in the video |

## Build steps

Each step: tests first, then code, then commit.

1. **`shirts.py`.** Tests on drawn people: each colour is named; skin isn't
   red; pink isn't red; a head cut off still reads the shirt; legs only gives
   nothing; votes need 3 readings; a number that moved on is forgotten.
2. **The app's side.** Tests through the HTTP server: the right person is
   locked and followed; `several` and then "left" picks the left one; refused
   with the page closed; polling facts for 5 s doesn't keep `Follow` on;
   clicks behave as before; no `/voice/` without `--voice`.
3. **`voice_mind.py` and `robot_client.py`.** Tests: phrases to commands (and
   chat that isn't one); remarks come once and not too often; replies never
   contain the stop word; model down, garbage or slow.
4. **Speech and sound.** Tests with real models, skipped without them: a
   spoken command comes back as the right command; the stop word is heard
   over the robot's own voice; ordinary talk doesn't set it off.
5. **`voice.py`,** then the same loop in the sim.
6. **Sim checks:** two people in red and blue, spoken "follow the person in
   the red shirt" follows red; then "the blue shirt" switches; two reds makes
   it ask; "stop" stops it; a pink shirt isn't taken for red.

## Not shown by the sim

Motor noise at the microphone, echo in a room, whether the Jetson keeps its
frame rate with a language model running, and real light on real shirts.
Measure those on the robot before relying on them.
