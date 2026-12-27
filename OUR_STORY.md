<div align="center">

# 🌲 The Night `OTY182` Caught a Forest Lying

### *How an offline wildlife detective turned a freezing Ooty night into a Top-9 National Hackathon win*

![OOTY HACKS 2026](https://img.shields.io/badge/OOTY_HACKS_2026-Top_9_Winner-10b981?style=for-the-badge)
![Award](https://img.shields.io/badge/Award-Adaption_AI_Credit_Winner-f59e0b?style=for-the-badge)
![Team](https://img.shields.io/badge/Team-OTY182-06b6d4?style=for-the-badge)
![Tests](https://img.shields.io/badge/Checks_Passing-17%2F17-10b981?style=for-the-badge)
![Mode](https://img.shields.io/badge/Offline--First-CPU_Ready-111e24?style=for-the-badge)

</div>

---

Picture a freezing December night in Ooty. Around you, **260+ teams** are staring at laptops, drinking hot tea, talking loud about fancy AI words. Your team — **`OTY182`** — gets handed a hard wildlife mission:

> **Build something that listens to a forest, looks at trail cameras, and figures out what's really living there.**

---

## 📊 At a Glance

| Milestone | Result |
| :--- | :--- |
| 🏁 **Field** | 260+ teams · National 24-hour hackathon |
| 🧗 **Shortlist** | Top 60 Finalists |
| 🏆 **Finish** | **Top 9 Winning Teams** — *Adaption AI Credit Winner* |
| 🛡️ **Integrity** | `17 / 17` automated checks passing · honest small-sample disclosures |
| 🔌 **Runtime** | Works **100% offline** on a regular CPU |

---

## Chapter 1 · The Honest Detective
*Building something that knows how to say "I don't know"*

Most apps do the same lazy thing: you show them a blurry frog they've never seen before, and they confidently shout **"ELEPHANT!"**

We decided to build the opposite — an offline wildlife detective called **CANOPY-OS**:

- 🔌 **Zero internet needed** — give it a forest photo or sound clip anywhere.
- 🌫️ **Clears Ooty fog** without destroying the original camera-trap image.
- 🐸 **Splits overlapping calls** when birds and frogs talk over each other.
- 🌧️ **Throws away junk** — wind, rain, and blank noise get filtered out.
- ✋ **Refuses to fake an answer** — when it genuinely doesn't recognize an animal, it raises its hand and says:

> *"I've never seen this exact species before — closest cousin looks like a frog or bird. Scientists should check this."*

---

## Chapter 2 · The Midnight Twist
*The broken smoke alarm*

Halfway through the hackathon, a surprise mission dropped: **six messy spreadsheets** covering **120 forest sites** — **60 practice sites** (with real answers) and **60 hidden test sites** (no answers).

### Step 1 · Play janitor first
Before doing any math, our code cleaned up the mess:
- Fixed broken ID names → saved **`1,652` rows** from getting lost.
- Removed **`1,153` duplicate rows**.
- Separated **`443` dead-battery sensors** — because a turned-off camera doesn't mean *"zero animals walked by,"* it just means *"nobody was watching."*

### Step 2 · Play detective
Next, our code graded two sensor software versions — **`F1` (old)** and **`F2` (new)** — against the 60 practice sites' real answers.

And it caught a huge bug.

> **The new `F2` update was crying wolf more than twice as often** — **`2.28×` more fake alarms** (`3.87%` jumped to `8.83%`).

That mattered *a lot*, because the **`SOUTH` forest area** had switched completely to the buggy `F2` sensors. Anyone trusting the raw numbers cheered: *"Great news! Wildlife in the SOUTH went up **`+11.5%`**!"*

### Step 3 · Flip the story upside down
Our program subtracted the fake alarms on the **60 hidden sites** and exposed what was really happening:

| What People Saw | Naive Raw Count | What Was Actually Happening |
| :--- | :---: | :---: |
| **`SOUTH` forest region** | `+11.5%` *(looks like a boom)* | **`-4.0%`** *(actually shrinking)* |
| **Rare species `SP07`** | `-3.3%` *(looks almost fine)* | **`-20.4%`** *(actually crashing)* |

### Step 4 · Help rangers spend a tight budget
Finally, the app asked:

> *"Rangers only have **30 units of budget**. Which hidden spots should they hike out and check?"*

Out of all **60 hidden sites**, the math picked the exact **21 best places** — more than **twice as useful** as picking spots at random.

---

## Chapter 3 · The Sponsor Check
*Why Adaption AI picked `OTY182`*

One mandatory rule of the hackathon was simple: **really use Adaption AI — don't fake it.**

Instead of doing one quick throwaway call, we actually ran all four of its tools and saved a clean trail of receipts:

| Tool | What We Did | Verified Result |
| :--- | :--- | :--- |
| **Adaptive Data** | Grounded & cleaned our wildlife dataset | Quality **`8.0 → 8.7`** (`+8.7%`) |
| **AutoScientist** | Trained a custom helper AI on `1,080` examples | **`69.7%`** win rate |
| **Invent** | Submitted a `300`-row synthetic test job | Logged honestly *(output not downloaded)* |
| **Deployed Stack** | Wired an online helper stack with offline backup | Zero crashes when internet drops |

> **Transparency note:** Adaption's SDK didn't include per-job credit debit inside the saved JSON receipt files, so exact credit usage is tracked directly on the Adaption Labs billing dashboard.

---

## Chapter 4 · Cleaning Our Own Mess Before the Whistle

Right before the deadline, we stopped adding flashy features and ran a brutal self-check. That caught real bugs before judges ever saw them:

- [x] **19 working sensors** had a weird `-5` glitch that made them look like dead batteries — **fixed.**
- [x] **Backup ZIP** missed **2 database rows** — **fixed.**
- [x] **Camera boxes** were shifted slightly on tall photos — **fixed.**
- [x] **UI labels** had a few outdated/confusing strings — **fixed.**
- [x] **`17 / 17` automated checks** passed — and wherever sample sizes were small, we told the truth instead of bragging about fake perfection.

---

## Epilogue · From Freezing Hall to the Winners Poster

When the **Top 60 Finalists** list dropped (out of **260+ teams**), **`OTY182`** was on it.  
When the final **Winners** poster dropped, only **9 teams** made the page:

- 🥇 **3** Prize Winners
- 💼 **3** Internship Winners
- ⚡ **3** **Adaption AI Credit Winners** — and right in the middle sat **`OTY182`**.

> It wasn't a lucky fluke, and it wasn't the grand prize trophy either — it was a real, earned **Top-9 national category win**.

---

## 🎤 The 3-Sentence Summary

> *"We built an offline wildlife app that says **'I don't know'** instead of guessing wrong animals. When the midnight data dropped, our code automatically caught a buggy sensor update creating **`2.28×` more fake alarms**, uncovered a real species decline hiding behind a fake boom, and picked the **best 21 spots** for rangers to check. Out of **260+ teams**, we made **Top 60** and finished as one of the **9 winning teams**."*

---

<div align="center">

<sub>Built with tea, cold hands, and honest debugging at <strong>OOTY HACKS 2026 — The Summit Expedition</strong> · Team <strong>OTY182</strong></sub>

</div>
