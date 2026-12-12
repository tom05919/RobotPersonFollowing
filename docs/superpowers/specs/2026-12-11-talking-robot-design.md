# Talking robot: design and build steps

Branch `w14-talking-robot`. Ty asked for it on 2026-12-11. Updated 2026-12-12 to
what was built and measured. Run on a Mac and in the sim, not yet on the Jetson.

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
| Speech to text | Moonshine base | 40 commands in 5 voices, exactly right: 39 in quiet, 36 at 10 dB, 34 at 3 dB. Parakeet 110M: 39, 38, 31. Moonshine tiny once heard "left" as "right" |
| Its voice | Piper, `en_GB-alan-medium`, lowered and roughened | 0.045 s per second of speech on the Mac's CPU; Kokoro takes 0.95. Piper's Ryan is for non-commercial use only |
| How words sound | A pronunciation list (`lexicon-en-us.txt`) | sherpa-onnx 2 dropped the engine that worked it out. Words not in the list are skipped in silence, so common missing ones are respelled (`RESPELL`) |
| Sound card | `miniaudio` 1.73 (MIT) | Ready-built for both, so no `sudo apt` on the Jetson |
| Language model | Qwen3-1.7B (Q4_K_M, 1.1 GB, Apache-2.0) in `llama-server`, over HTTP | Short, eerie answers that stay in character. Qwen3.5-2B rambled and made up facts; LFM2.5-1.2B was bland and dropped the act. Its own process, and `--llm` can point at a laptop instead |
| Who decides to move | Word rules first. An order has to open its clause ("follow the...") or be asked for ("can you follow..."). The model is asked only when the words sound like a command and the rules can't read it, and its answer must fit a fixed JSON schema | A chatty model can't invent a movement, and "my cat likes to follow me" isn't an order |
| "Stop" | A keyword spotter that listens all the time, also while the robot talks. The transcript is checked too | It doesn't wait for the sentence to end, or for the language model |
| Other ways to say it | "Go away", "leave me alone", "don't follow me", "wait", "get away from me" and the like, from the transcript. Any refusal to be followed counts. Generous on purpose | A stop it needn't have made costs nothing. But it only hears these while it's silent |
| Quiet speakers | `Volume` raises the sound by how quiet the background is | The voice detector misses quiet speech: 54 of 60 sentences found without it, 60 of 60 with |
| Hearing itself | Speech heard while it talks, and for 0.25 s after, is dropped. The stop word isn't, so the robot never says it, and its written lines avoid words that sound like it ("step", "someone should"). Before each sentence `SelfCheck` listens to it and marks where it might be mistaken | No echo cancellation on the $8 sound board. A Bluetooth speaker plays late, so all of this shifts by `--speaker-delay` |
| Follow gap | 1.0 m with `--voice` and the direct controller (`VOICE_FOLLOW_DISTANCE`). The stack keeps its own, 1.2 m (`--follow-distance`) | At 0.5 m the camera sees only legs (computed from the placeholder camera height and tilt) |

## Picking by shirt (`shirts.py`)

- **Where the shirt is:** the middle of the box, 17-36% of the way down, when
  the whole person is in the picture. When their head is cut off but their
  feet aren't, the rows where a body 0.95-1.35 m up would be at their
  distance. Feet cut off too: no reading.
- **What colour it is:** each pixel gets one of 11 names from its hue,
  saturation and brightness. A reading is the share of pixels per name.
- **Checked on real pictures:** 541 from the robot's recordings of 2026-12-11. The
  limits first set on the sim's people named 17 of 42 real tops right: this camera
  turns black cloth blue, pale pink nearly grey and shaded white grey, and T-shirts
  end higher than the sim's jumpers. Now 40 of 42 (the same pictures the limits were
  set on). Red cloth there (shorts, a bag) reads 70-100% red, and nobody's top reads
  red who isn't wearing it. Nobody wore a red shirt.
- **It needs the camera's aim** (`--pitch`) when a head or feet are out of the
  picture. With 0 instead of the 14 degrees or so the recordings show it reads jeans.
- **Votes:** the average of a track's last 8 readings, once it has 3.
- **Match:** everyone whose shirt is more than half that colour or, failing
  them, at least 35%. If two people match, the robot asks "left or right?".
- **"Follow me":** the nearest person.

Answers are codes, so the voice program chooses the words: `nobody`,
`no_match`, `several`, `unclear` (their shirt isn't in view: step back),
`page_closed`, `no_robot`, `latched`.

## Safety

- **The page must be open.** `Follow` still turns off 3 s after the page's
  last `/status` poll, because the page has the Stop button. A spoken "follow"
  is refused when no page is open. `/voice/facts` doesn't count as a poll.
- **`/stop` is the page's own stop.** Same code, same robot commands.
- **A stop calls off every order given before it.** The app counts stops, and
  refuses a spoken order that carries an older count. So Stop on the page also
  ends a search ("follow the red shirt", nobody in red yet), and it doesn't
  matter whether a stop or a slow "follow" arrives first.
- **Nothing slow stands between a stop and the wheels.** The stop word, the
  transcript and the language model each have their own thread. A stop that
  doesn't get through is tried again as soon as the app answers.
- **The questions everyone asks have written answers** ("why are you following
  me?", "what do you want?", "are you going to hurt me?"). The small model said "I
  don't know. Maybe it's just... something" to most of them.
- **If the language model is down,** commands and "stop" still work, and the
  robot says lines written in advance.
- **What it says to strangers:** eerie and curious. No threats, nothing
  sexual, no insults, nothing about anyone's body, race, religion or health.
  If someone sounds really upset it stops and says something kind, without the
  model. Replies are cut at 35 words.
- **If the voice program ends,** is killed, its terminal closes, or its
  microphone is unplugged, it stops the robot on the way out. Only if it hangs
  or gets `kill -9` does the robot carry on, with the page's Stop still there.
- **The list of things it won't say is a list.** It catches what we thought of
  and what the models really said, not everything a model could.

### How far to trust a spoken "stop"

The whole chain (stop word, transcriber, `voice.py`), in simulated sound, with
"stop" said at random moments while the robot talks or just after, 66 times per
row (2026-12-12):

| The robot's voice at its microphone, beside the person's | Said while it talks | Said while it's silent |
|---|---|---|
| a quarter as loud | 92% | 18 of 18 |
| half as loud | 90% | 17 of 17 |
| as loud | 76% | 21 of 21 |
| twice as loud | 37% | 15 of 15 |

It stops about 1 s after the first sound. The robot takes its own voice for a
"stop" about once in 370 of its written sentences, and stops. Measure the first
column on the robot: with the speaker next to the microphone it could
well be the last row. Pointing the speaker away helps. A USB speakerphone that
cancels its own echo would help most. Until then the page's Stop button is the
one to rely on.

The stop word's model is deaf for a moment after each 1.5 s of silence, when it
starts over. Three of them run in turn, so two are always listening.

## Files

| File | What it does |
|---|---|
| `jetson/shirts.py` | Shirt colours per box, votes per track, who matches |
| `jetson/follow_person.py` | `--voice`, `pick()`, `voice_follow()`, `voice_facts()`, the `/voice/` endpoints |
| `jetson/robot_client.py` | Talks to those endpoints |
| `jetson/voice_mind.py` | Commands from words, what's worth remarking on, the persona, the language model client |
| `jetson/voice_speech.py` | Ears (volume, voice detection and speech to text), stop word, voice and its eerie effect |
| `jetson/voice_audio.py` | Microphone, speaker |
| `jetson/voice.py` | The program: puts them together |
| `jetson/setup/voice_models.sh`, `jetson/run_llm.sh` | Get the models; run the language model |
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

## Sim results (2026-12-12)

`sim/run_voice.py`. With `--controller stack`, seeds 0 to 5, language model off
for the last: all 114 checks pass. With `--controller direct`: SEEDS. Four seeds run before that found and fixed: "I follow the person in the red
shirt" (speech to text added the "I") taken for talk; "the last one" for "the left
one" not asked about again; one "stop" ignored because the robot's own words
just before had sounded like it. An independent review of the code then found ten
more problems, all fixed and tested: ordinary sentences taken for orders ("I don't
want you to follow me" made it follow them), the page's Stop not ending a search,
"leave me alone" waiting for the language model.

**The sim's colours.** MuJoCo 4 draws the people's clothes darker and stronger than
their textures: a pink shirt comes out red. `run_voice.py` draws them true
(`sim_camera.TRUE_COLOURS`). Tom fitted `target_lock.py` on the dark ones, so his
runs still use those. With true colours his five scenes still pass, but `lookalike`
has 2 identity switches (0.1 s on the wrong person) where it had none.

**Use `--controller direct` for talking.** Standing in front of it at 2.6 m, beside
someone dressed much like them, with a 1 m gap asked for:

| | nearest it came | lost them |
|---|---|---|
| `direct` (camera alone, the default) | 1.11 m in 4 of 4 runs | never |
| `stack` (LiDAR) | 0.76 m in 3 runs, 0.46 m in the fourth | 73% of the fourth |

`stack` overshoots the gap, and at that range the lock can lose someone. Then it
does what it's built to do, drive to where it last saw them, and they're still
standing there: up to 0.25 m/s toward a person 0.8 m away. For Tom, before `stack`
runs near people.

## Not shown by the sim

Motor noise at the microphone, echo in a room, a red shirt in real light, and what hearing and
the voice cost the Jetson's CPU. Measure those on the robot before relying on them.

## On the Jetson (2026-12-12)

The language model only, next to the live follow app with the robot standing still
(`bench_llm.py`, branch `w15-jetson-llm-bench`):

- **Frame rate:** 9.3 to 7.8 a second while it writes, unchanged while it's silent.
- **Memory:** 1.6 to 1.8 GB. 2.4 GB were left at worst.
- **Waiting:** the first sentence is ready in 0.6 s, 1.1 s at the 90th percentile. The
  first answer ever took 5 s, so `voice.py` asks it something as it starts (`wake()`).
