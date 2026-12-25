# The gate

The gate decides whether an engine is correct, and whether it is faster than the best one so far. No person takes part.
It assumes that the author of an engine wants to pass, by mistake or by design, without doing the work.

    bolide gate engines/rice_cells/lockstep-avx512

prints one sentence, keeps it in the ledger, and ends with 0 (accepted), 1 (rejected) or 2 (no answer, because the
machine or the gate itself has a problem). A kernel takes about a minute. A reader takes about five, because it opens
every survey image in every session. When others measure on the same machine, they take turns, and it takes longer.

## How a verdict comes about

1. **Copy.** The gate copies the folder and takes its hash. An engine consists of text files, at most 1 MB in all.
2. **Build.** The commands of `engine.toml` run in the sandbox. They see the engine, `bolide.h` and the compilers of
   the machine, and can write to `/tmp` only. There is no network. A kernel is built twice and has to give the same
   library, whose hash is in the ledger.
3. **Seed.** Only now the gate draws the seed of all problems, so nobody can know them while an engine is written.
4. **Probes.** A kernel gets 3,000 problems and a reader 500, and every bit of the answers is compared. A kernel gets
   each problem three times: with a closed page behind every array, with one in front of it, and from four threads at
   once, with arrays that start anywhere and with its static memory closed after the first call. The padding is random
   each time. After each call, the registers of the caller and the state of the processor have to be what they were.
   Then a part of the problems goes to the `checked` build. A reader is also asked about three images that are open at
   once, in turns, and for 3,000 tiny cutouts in one call.
5. **Damage.** 1,000 damaged streams or 200 damaged files. The engine may refuse them, but it has to come back within
   its bounds, and the padding may not change what it says. A kernel that does not refuse a stream has to give the end
   states of the reference. The ledger notes how often it noticed the damage.
6. **Old problems.** What an engine has failed at comes back for every later one. So nobody gets through by trying
   again until the seed is kind. Problems with answers count only for the gate that gave them, and damaged files always.
7. **Contest.** The engine and the best one so far work on the same questions in turns, as the next section describes.
8. **Verdict.** An engine that gets here is accepted. It is promoted, and so becomes the engine to beat, when the lower
   end of the 95% range of its gain is above 1.05, or when there was no other.

## How the time is measured

- **An engine works on the clock or not at all.** Its process is stopped between two questions. The clock starts before
  the question is visible, and ends when the answer is there. CPU time at any other moment is added. A kernel has 0.25 s
  for what it does while it is loaded. An engine that wakes itself while another one is timed takes the core from it, so
  it is rejected. Up to 0.1 ms and 2% of the other one's time are let pass, because a thread that was interrupted on its
  way to a stop still has to get there.
- **Engines share nothing.** Each has its own copy of every file. Otherwise one could throw the pages of a file out of
  memory or lock it, and the next one would have to wait. When the best engine fails next to a new one, it is asked
  again on its own, and only what it does then costs it its place. When it fails twice, but only next to the new one,
  the gate gives no answer, and somebody has to look at both.
- **Nobody knows the questions.** Kernels get cells of real images, in which the differences between neighbours were
  shuffled, or random numbers to convert. A few of them hold what is rare in images, such as raw blocks, very long codes
  and missing pixels. Cells have 64, 128 or 256 pixels, so nothing is won by being fast for one size only. Readers get
  copies of real files, compressed again a moment ago. In them the image is moved round, and neighbours have changed
  places, because the masks of the corpus fit into 250 KB of text and a reader could know them by heart.
- **Everything counts.** Each session is a new process on one core. A reader opens each image twice, for 1,000 cutouts
  and for 10, and the time of `open` is part of both. So decoding a whole image in advance does not pay. There are 15
  sessions for kernels and 6 for readers, and only one when an engine needs more than twice the time of the best one.
- **A fast answer has to be right too.** The answers of readers are compared as in the probes. Kernels answer to a
  clerk, a second process on the same core. It hands out a few problems at a time, keeps the clock, and compares an
  eighth of all answers, at places that nobody can foresee. The next answers go to the same memory, as they would in a
  program that uses its buffers again.
- **No check can be left out for speed.** In every session, one stream of each question is damaged in a new way. A
  closed page follows each stream, so a decoder that does not look where it reads ends there. A reader gets a file whose
  end is missing, between two questions that count.
- **The range needs no assumption about the noise.** The gain of a session is the geometric mean over all questions. The
  range comes from the order of these gains, like that of a sign test.
- **Nobody gets promoted by trying often.** A range of 95% is wrong once in a while, and engines come day and night. So
  all engines that race against the same best one share the 5%. After 10 that have lost, the lower end has to hold with
  99.5%, which takes 9 sessions instead of 6. Only an engine that has won all others gets the additional ones.
- **Nothing is remembered.** The last question comes once more. A kernel that needs less than half the time for it is
  rejected. For a reader it is only noted, because the contest never uses a position twice.
- **Nothing is hidden.** Readers are timed on the public files as well. One that is more than twice as fast there as on
  a copy knows the file, and is rejected. Since the contest is already what an audit would be, a time below the limit of
  the machine means that the limit is wrong, and the verdict says so.

## How to write an engine that passes

- **Start from an accepted engine**, and read [the contract](contract.md). `engine.toml` is described in
  [interfaces.md](interfaces.md).
- **A kernel can use memory and nothing else.** A file, a thread, a signal handler or a socket ends it. It has 2 GB,
  and 256 KB of stack. Memory that it writes to belongs to one thread, so declare it `_Thread_local` or put it on the
  stack. What it takes from the heap, it gives back.
- **A reader can use one thread, and the packages that it names in `packages`.** It cannot start processes or write
  files, and `mmap` without a file has to be private. Libraries may keep up to 32 threads that do nothing. Import
  packages at the top of the module, because the memory that they take is free only until the first `open`.
- **`prepare` has 5 minutes for a file, and 15 for all files together.** It is called for a few hundred files, each time
  in a new process, so what it imports counts as well.
- **A kernel needs a `checked` build**, made from the same code. It finds mistakes inside your own arrays, where no
  closed page lies. The gate brings GCC's library for `-fsanitize=address`, which also serves Rust.
- **After a rejection**, look at the smallest problem that shows it. `label` says what it was, and the other names are
  those of the classes in `batches.py`:

      problem = numpy.load("ledger/problems/my-engine-208512.npz")

  `bolide gate FOLDER --seed 208512` poses the same problems again. A verdict with a given seed is not kept, because
  its problems were known.
- **Do not aim at 1.05.** The noise of the machine is part of the range, so a gain of 5% is not enough to show 5%.

## The ledger

`ledger/` holds `ledger.jsonl` with one verdict per line, the sources of every engine by their hash, and the problems
that engines failed at. `$BOLIDE_LEDGER` moves it to another place. A package that has no version, such as bolide in
this repository, is kept like the sources of an engine. So a new core races against the old one, although the engine
around both is the same.

- `bolide ledger check` finds every change in the past, because each line holds the hash of the line before. It cannot
  see that lines are missing at the end. So write the last hash down somewhere else, for example in a commit message,
  and pass it to the next `bolide ledger check HASH`.
- `bolide ledger show` prints all verdicts in short, and `show 17` the whole line 17.
- `bolide ledger replay` judges every engine again, with its old seed, and lists the verdicts that differ: accepted or
  not, or a gain whose old and new range have nothing in common. Run it after each change to the gate or the probes. New
  probes give new problems for the same seed.
- `bolide scoreboard` shows the limit divided by the time for the best engines, with the widest gap first.

## What it needs, and what it cannot see

The gate runs on Linux, on x86-64 or 64-bit ARM, with bubblewrap and a C compiler, as an ordinary user or as root in a
container that may make namespaces. Ubuntu 24.04 forbids ordinary users to make them, until
`sudo sysctl kernel.apparmor_restrict_unprivileged_userns=0`. Where the sandbox has a hole, the gate judges nothing.

- **An engine that behaves while it is judged** and does something else afterwards. Its sources are in the ledger. That
  includes a `checked` build from other code, and a build that rarely gives another library, or does so on another day.
  So compare the hash of the library that you use with `steps.build.library` in the ledger.
- **A rare mistake, at first.** 200 damaged files are some of very many. With twelve seeds, three readers that are right
  otherwise crashed in 2, 8 and 9 verdicts. Once a crash is found, it is found in every later engine.
- **Up to 63 bytes behind `out`.** The array is aligned to 64 bytes, so the closed page cannot always follow at once.
  The gate sees when these bytes change, but not when a kernel reads them and writes the same back. In a program with
  many threads, that could undo what another thread has just written. bolide itself leaves this room free.
- **Sizes that it never tries.** No call has more than 20,000 cells, 140,000 pixels in a cell or 70,001 values to
  convert, and no stream has a megabyte. A kernel that counts bits in a signed integer fails only beyond 256 MB. Blocks
  of 16, pixels of one byte, and cells of other sizes than 64, 128 and 256 pixels are checked, but never timed.
- **What a kernel hides on purpose in its own process.** It can change the code of the harness in memory. So the checks
  of registers, of the state of the processor and of static memory find mistakes, not malice. Answers, faults and time
  do not depend on it, because they are taken from outside.
- **Rare faults between threads.** Shared static memory is found at once, shared memory on the heap only when two calls
  meet in it. Leaks count from 1 MB on, and only those on sound streams.
- **Why a process was killed.** Linux kills programs when memory runs out, and a kernel can do the same to itself. Both
  give no answer, so such an engine is never accepted, but it is not rejected either.
- **A reader that is careless with damaged files only while it is timed**, unless the end of the file is missing. The
  contest has no other damage for readers, because then the best engine could lose its place in any verdict by a rare
  crash.
- **A library that reads memory which is not its own**, without a crash and without a wrong pixel. Closed pages and
  memory checkers are for kernels only.
- **Threads on a busy machine.** A reader is rejected when it keeps more than 1.2 cores busy, so not while other work
  takes these cores. Threads gain nothing in the contest, where every engine has a single core.
- **What is in a package.** The ledger knows its version and the hash of all files that come with it, but not its
  source. A compiled file in `__pycache__` that differs from its source is not even in the hash.
- **A whole image in memory**, when its pixels fit into the size of the file and 64 MB. Small images of the corpus do,
  and masks. The contract forbids it. The reader pays for it when it is asked for 10 cutouts.
- **Other work on the machine.** The gate takes `/tmp/bolide-timing.lock` while it measures. Work that ignores the
  lock makes the range wider, so it can cost an engine its promotion, but it hardly ever gives one. With three other
  agents at work, the gain of a session between two identical readers scattered by 2.2%. With this noise, a copy of the
  best engine gets promoted in none of a million simulated verdicts, one that is 3% faster in 8, one that is 8% faster
  in 42% and one that is 10% faster always. The range holds in 97% of them. With eight times the noise, the copy gets
  promoted in 0.08%. But the range only knows what changes from session to session, and not what slows one engine down
  for all of a verdict.
- **Who can write to the ledger or change the gate.** Then every line can be written anew, and only the hash that was
  noted elsewhere or a replay shows it. A gate that is stopped before its verdict leaves no line at all.
