# The abacus archive, format 4

This page is enough to write a decoder: a program that turns a file written by `abacus compress`
back into the original bytes. It is kept exact so that a second decoder, written from this page
alone by someone who has not seen `src/`, can confirm that an archive of a given size really holds
the text. All arithmetic is on unsigned integers; "mod 2^32" and "mod 2^64" mean the product is
truncated to that many bits. `>>` is a logical shift and `/` is integer division rounding down.

Format 3 adds two things to format 2 and changes nothing else: a stage may have a selector
(sections 2 and 5.5), and the model may carry state maps (sections 6.3 and 8). A format-2 archive
begins `ABACUS2`, uses neither, and is otherwise read exactly as this page says. Format 4 adds
atoms 39 to 42 (section 6.4) and changes nothing else, and its archives begin `ABACUS4`; a
format-3 archive begins `ABACUS3` and names none of those four. The program has atoms newer than
this page. A model text that names an atom missing from the table in section 6.2 is outside the
page, and a decoder written from it must refuse the archive.

## 1. Layout

| Bytes | Content |
|---|---|
| 8 | the ASCII text `ABACUS4` and a newline (0x0A) |
| 8 | N, the length of the original, little-endian |
| 4 | M, the length of the model text, little-endian |
| M | the model text (section 2) |
| ... | one class map (section 7) for each `@classes` line of the model text, in order |
| ... | the state maps (section 8), if the model text has an `@states` line whose first number is above 0 |
| rest | the coded stream (section 3) |

## 2. The model text

Lines of ASCII. Blank lines and lines starting with `#` are ignored. A line starting with `@` sets
a number:

| Line | Meaning | Default |
|---|---|---|
| `@bits B` | each stage's slot table has 2^B buckets | 19 |
| `@limit L` | calibration cells halve past this total | 4096 |
| `@prior P` | calibration prior weight | 2 |
| `@decay D` | 1: counters decay; 0: they do not | 1 |
| `@classes K V` | a class map follows in the archive. K and V record how the map was learned and play no part in decoding: the map's own bytes give its class count and its default class (section 7) | none |
| `@sel S` | a stage with a selector has S selected calibration tables | 64 |
| `@sprior Q` | the weight a selected cell gives to the stage's own cell (section 5.5) | 1024 |
| `@states a b c d` | the state maps follow in the archive; the four numbers are the state counts of levels 0 to 3, and a 0 ends the levels | none |
| `@statemin m` | how the state maps were learned; plays no part in decoding | |

Every other line is one **stage**: atom names separated by commas, or the single character `-` for
a stage with no atoms. The stages form the chain in the order written. A stage line may end in
`/` and one more atom name: that atom is the stage's **selector** (section 5.5), and it is not part
of the stage's key. The atom names and their index numbers are in section 6.

## 3. Decoding

Keep the bytes decoded so far (the history), the atom state (section 6) and the stages (section
5). For each of the N bytes:

1. Read the 43 atom values from the atom state.
2. For each stage compute its key from those values and find its slot for the first nibble. For
   each stage with a selector, find its selected table from the selector's value (section 5.5);
   it holds for the whole byte.
3. Eight times, most significant bit first: compute p, the chance in 4096 that the bit is 1
   (section 5.3); decode the bit from the stream with p (section 4); update every stage with the
   bit (section 5.4). After the fourth bit, find each stage's slot for the second nibble and set
   the bit context back to j = 1 (section 5.1).
4. Append the byte to the history and update the atom state with it.

## 4. The stream

State: x1 = 0, x2 = 2^32 - 1, and x = the first four bytes of the stream, big-endian. A read past
the end of the stream gives 0. To decode a bit with p:

```
mid = x1 + ((x2 - x1) >> 12) * p
bit = 1 if x <= mid else 0
if bit == 1: x2 = mid   else: x1 = mid + 1
while (x1 >> 24) == (x2 >> 24):
    x1 = (x1 << 8) mod 2^32
    x2 = ((x2 << 8) mod 2^32) + 255
    x  = ((x << 8) mod 2^32) + next stream byte
```

## 5. A stage

A stage has its list of atoms, a slot table of 2^B buckets of 64 bytes, all zero at the start, and
a calibration table of 33 x 256 cells, each two counts (c0, c1), all zero at the start.

### 5.1 Key and slot

The key of a stage for the current byte, from the atom values v[]:

```
h = 0x9E3779B9
for each atom a of the stage, in the order written:
    h = ((h xor v[a]) * 0x85EBCA6B) mod 2^32
    h = h xor (h >> 13)
key = h
```

A nibble's slot is found with nctx = 0 for the first nibble. For the second, nctx = 16 + v, where v
is the number from 0 to 15 that the byte's first four decoded bits spell (so nctx runs from 16 to
31; the key is the same for both nibbles):

```
x      = ((key + nctx * 2^32) * 0x9E3779B97F4A7C15) mod 2^64
bucket = ((x >> 40) + (x mod 2^15) * 2^24) mod 2^B
tag    = (x >> 16) mod 2^16        stored low byte first
```

For B up to 24 the bucket is `(x >> 40) mod 2^B`; the second term supplies index bits to larger
tables only.

A bucket is two slots of 32 bytes. A slot is a 2-byte tag, then for j = 1..15 the two counters of
bit context j at bytes 2j (count of 0s) and 2j+1 (count of 1s). Use the first slot if its tag
equals the tag, else the second if its tag does. Otherwise claim one: let seen0 and seen1 be the sum
of bytes 2 and 3 of the first and of the second slot; take the second slot if seen1 < seen0, or if
they are equal and bit 15 of x is 1; else the first. Set the claimed slot's 32 bytes to zero and
write the tag. (An empty slot is all zero, so it already "has" tag 0. That is intended.)

At the start of each nibble the bit context is j = 1, and after each bit of the nibble it becomes
2j + bit, so j stays within 1..15 while a bit is being predicted.

### 5.2 Fixed tables

```
knots = 1 2 3 6 10 16 27 45 73 120 194 310 488 747 1101 1546 2047 2549 2994 3348 3607 3785
        3901 3975 4022 4050 4068 4079 4085 4089 4092 4093 4094                 (33 numbers)

squash(d), for d in -2047..2047, floor division and remainder as for a mathematical integer:
    w = d mod 128 ; i = floor(d / 128) + 16
    squash = (knots[i] * (128 - w) + knots[i+1] * w + 64) >> 7
squash(d) = 0 for d < -2047 and 4095 for d > 2047

stretch[p], for p in 0..4095: the least d in -2047..2047 with squash(d) >= p, or 2047 if none
center[j],  for j in 0..32:   squash(128 * j - 2048), raised to 1 if it is 0
level[n],   for n in 0..255:  the number of these that are <= n, minus one:
                              0 1 2 3 4 5 6 7 8 10 12 16 20 28 40 64
```

### 5.3 Predicting a bit

p starts at 2048 and passes through the stages in order. In each stage, with n0 and n1 the two
counters of the current bit context:

```
state = level[n0] * 16 + level[n1]
pos   = (stretch[p] + 2048) * 32
lo    = pos >> 12 ;  w = pos mod 4096
value(j) = (c1 * 4096 + P * center[j]) / (c0 + c1 + P)      for the cell (j, state)
p     = (value(lo) * (4096 - w) + value(lo + 1) * w) >> 12 ,  then held within 1..4095
near  = lo + (w >> 11)
```

The stage remembers `near` for the update. The p that leaves the last stage decodes the bit.

### 5.4 Updating with the bit

In each stage, in order:

```
cell (near, state): add 1 to c0 if the bit is 0, to c1 if it is 1;
                    then if c0 + c1 > L: c0 = c0 >> 1, c1 = c1 >> 1
counter of the bit seen: add 1, stopping at 255
if D = 1 and the other counter is above 2: other = other / 2 + 1
```

`state` here is the one computed in 5.3, before the counters change.

### 5.5 A stage with a selector

Such a stage has its own calibration table, T0, used as in 5.3 and 5.4, and S more, T1 to TS, each
33 x 256 cells of two counts, all zero at the start. At the start of a byte, with v the value of
the selector atom:

```
x = v xor (v >> 6) xor (v >> 12) xor (v >> 18) xor (v >> 24) xor (v >> 30)
t = 1 + (x mod S)
```

Tt is the stage's selected table for all eight bits of the byte. Predicting differs from 5.3 only
in `value`. With (c0, c1) the cell (j, state) of T0 and (d0, d1) the same cell of Tt:

```
own(j)   = (c1 * 4096 + P * center[j]) / (c0 + c1 + P)
value(j) = (d1 * 4096 + Q * own(j)) / (d0 + d1 + Q)            if Q > 0
value(j) = (d1 * 4096 + P * center[j]) / (d0 + d1 + P)         if Q = 0
```

Updating adds the bit to the cell (near, state) of Tt, with the same halving past L, and, if
Q > 0, to the same cell of T0 as well. If Q = 0, T0 is neither read nor counted. The counters are
updated as in 5.4.

## 6. The atoms

The atom state is updated once per byte, after the byte is decoded. Atom values are 32-bit. In what
follows n is the length of the history h[0..n-1] and `class(b)` is 1 for `a`-`z`, 2 for `A`-`Z`,
3 for `0`-`9`, 4 for a space, 5 for a newline (0x0A) and 6 for anything else. A **word byte** is an
ASCII letter or an apostrophe (0x27). `lower(b)` is b + 32 if b is an upper-case letter (`A`-`Z`)
and b otherwise; `upper(b)` is b - 32 if b is a lower-case letter (`a`-`z`) and b otherwise; on a
string they apply to each byte.

State, all zero or false at the start: w0, wl, ups, first_up, w1, w2, w3, cw1, wpos, line_start,
prev_line_start, line_hash, lw, lw_done, sp, lsb, pp, pd, mptr, mlen, m4key, k1, k2, k3, j1, j2; a
table `match` of 2^22 numbers and a table `m4` of 2^22 numbers, all zero; and, for each level of
the state maps, the list of that level's states by position (section 6.3). The recent-text atoms
(section 6.4) add the state word_start, cur_word, clause_start, last_end, syl, prev_vowel,
speech_lower, speech_long, prev_speech_prose, prev_speech_line_len, last_speech_end_len, spk1, spk2,
fol_pair, fol_single, and the lists speakers, names, recent and ring. At the start it is zero,
false, empty or none, as the table of section 6.4 says, except that clause_start is true.

```
tail(k) = start with t = 0x2545F491; for each of the last k bytes b of the history, oldest first:
          t = ((t xor b) * 0x9E3779B1) mod 2^32;  the result is t >> 10
case()  = 0 if wl = 0; else 3 if ups = wl and wl > 1; else 2 if first_up; else 1
```

### 6.1 Update with a byte b (in this order)

Within a step the parts happen in the order written, and each reads the variables as they stand at
that point; a parenthesised list on each side of an `=` is assigned all at once.

1. If mptr > 0 and h[mptr] = b: mlen = min(mlen + 1, 32) and mptr = mptr + 1. Otherwise mlen = 0 and
   mptr = 0.
2. If n >= 4: m4[m4key] = b + 1.
3. Append b to the history. From here on n counts it. Then, for each level of the state maps in
   order, compute that level's state for the position n - 1 (section 6.3).
4. If n - 1 = line_start, lsb >= 2 and b is a lower-case letter: speech_lower = true.
5. If b is a word byte, in this order:
   a. if wl = 0: set first_up to whether b is an upper-case letter, and set word_start to n - 1;
   b. if b is an upper-case letter: ups = ups + 1;
   c. if wl < 20: byte number wl of cur_word (counting from 0) = lower(b);
   d. let v be true if lower(b) is one of `a` `e` `i` `o` `u` `y`, and false otherwise; if v is true
      and prev_vowel is false, syl = min(syl + 1, 15); then prev_vowel = v;
   e. w0 = ((w0 xor (lower(b) + 1)) * 0x2F0B4A47) mod 2^32;
   f. wl = wl + 1.
6. If b is not a word byte: prev_vowel = false. Then, if wl > 0 (a word has just ended), in this
   order:
   a. end = n - 1, prev = w1 and cur = w0, as they stand before the changes below;
   b. if 3 <= wl <= 20, in this order: (i) if lsb = 0, or (first_up and word_start > line_start and
      clause_start is false), push the first wl bytes of cur_word onto `names`; (ii) push the same
      bytes onto `recent` (section 6.4);
   c. find the follower candidates fol_pair and fol_single (section 6.4);
   d. add the record (prev, cur, end) to the ring (section 6.4);
   e. last_end = end;
   f. cw1 = case(); (w3, w2, w1) = (w2, w1, w0); if there is a first class map, (k3, k2, k1) =
      (k2, k1, 1 + class of w0 in it); if there is a second, (j2, j1) = (j1, 1 + class of w0 in it);
      if lw_done is false, lw = w0 and lw_done = true; wpos = min(wpos + 1, 15); then w0 = 0,
      wl = 0, ups = 0, first_up = false and clause_start = false.
7. If b is one of `.` `?` `!` `:` `;`: clause_start = true.
8. If class(b) = 6: pp = b and pd = 0. Otherwise pd = min(pd + 1, 12).
9. If b is a newline: let L = n - 1 - line_start, the length of the line just ended without its
   newline, and e = lsb as it stands before this step.
   a. If L = 0 (the line was empty), in this order: (i) if e >= 3, prev_speech_prose =
      (speech_lower or speech_long); (ii) last_speech_end_len = prev_speech_line_len; (iii) lsb = 0,
      speech_lower = false, speech_long = false, prev_speech_line_len = 0 and clause_start = true.
   b. If L > 0: lsb = min(lsb + 1, 15). Then, in this order:
      (i) if h[n-2] is a colon (0x3A): sp = line_hash;
      (ii) if h[n-2] is a colon, e = 0 and L + 1 <= 32 (the line is a speaker line): push the words
      of spk1, the previous speaker line, onto `names` (section 6.4); then spk2 = spk1; then
      spk1 = h[line_start..n-1], the line with its newline (L + 1 bytes); then push spk1 onto
      `speakers`; then clause_start = true;
      (iii) if e >= 1 and L >= 50: speech_long = true;
      (iv) if e >= 1: prev_speech_line_len = L.
   c. In both cases: prev_line_start = line_start, line_start = n, line_hash = 0, lw = 0,
      lw_done = false, wpos = 0, syl = 0 and prev_vowel = false.
   If b is not a newline: line_hash = ((line_hash xor (b + 1)) * 0x9E3779B1) mod 2^32.
10. If n >= 5: let key = tail(5). If mptr = 0 and c = match[key] is above 0: count l, the number of
    k = 0, 1, 2, .. with k < 32, k < c and h[c-1-k] = h[n-1-k], stopping at the first failure; if
    l >= 5, mptr = c and mlen = l. Then match[key] = n.
11. If n >= 4: m4key = tail(4).

### 6.2 The values

| Index | Name | Value |
|---|---|---|
| 0-7 | `b1`..`b8` | for `bk`: h[n-k] + 1, or 0 if n < k |
| 8 | `w0` | w0 |
| 9-11 | `w1` `w2` `w3` | w1, w2, w3 |
| 12 | `wl` | min(wl, 15) |
| 13-15 | `c1` `c2` `c3` | for `ck`: class(h[n-k]), or 0 if n < k |
| 16 | `col` | min(n - line_start, 63) |
| 17 | `ab` | with a = prev_line_start + (n - line_start): h[a] + 1 if line_start > 0 and a < line_start, else 0 |
| 18 | `l1` | h[line_start] + 1 if n > line_start, else 0 |
| 19 | `lw` | lw |
| 20 | `sp` | sp |
| 21 | `lsb` | lsb |
| 22 | `mb` | h[mptr] + 1 if mptr > 0, else 0 |
| 23 | `ml` | from mlen: 0 gives 0; 1-6 gives 1; 7-9 gives 2; 10-15 gives 3; 16-23 gives 4; 24-31 gives 5; 32 gives 6 |
| 24 | `m4` | m4[m4key] if n >= 4, else 0 |
| 25 | `pp` | pp |
| 26 | `pd` | pd |
| 27 | `cw` | case() |
| 28 | `cw1` | cw1 |
| 29 | `wpos` | wpos |
| 30-32 | `k1` `k2` `k3` | k1, k2, k3 |
| 33-34 | `j1` `j2` | j1, j2 |
| 35-38 | `s2` `s4` `s8` `s16` | for level l = 0, 1, 2, 3: st_l(n - 1) + 1 if the model has that level and n >= 2^(l+1), else 0 |
| 39 | `rb` | the byte given by the rules of section 6.4, plus 1; 0 if no rule gives a byte |
| 40 | `rq` | the value, 1 to 10, that the rule giving rb names in section 6.4; 0 if no rule gives a byte |
| 41 | `vp` | vp of section 6.4 |
| 42 | `syl` | syl |

### 6.3 Byte states

The state maps (section 8) have up to four levels, with z_l states at level l. Level 0 is a table
`pair` of 256 x 256 entries. Level l above 0 is a table `up_l` of (z_(l-1) + 1) x (z_(l-1) + 1)
entries. An entry is a state from 0 to z_l - 1, or the value z_l, which stands for a context the
model never met. st_l(t) is the level-l state of the 2^(l+1) bytes that end at history index t:

```
st_0(t) = pair[ h[t-1] * 256 + h[t] ]                                    for t >= 1
st_l(t) = up_l[ st_(l-1)(t - 2^l) * (z_(l-1) + 1) + st_(l-1)(t) ]         for l >= 1 and t >= 2^(l+1) - 1
```

Level l reads level l - 1 at two positions: the end of the older half of its span and the end of
the newer half. Before a level's span has begun it has no state, and its atom is 0.

### 6.4 The recent-text atoms

Atoms 39 to 42 (`rb`, `rq`, `vp`, `syl`) read the state below, which steps 4 to 9 of section 6.1
keep. Keeping it reads the history and w0, w1, wl, ups, first_up, line_start and lsb, and writes
none of them; no atom from 0 to 38 reads it. The four values are formed when the atoms are read
(section 3, step 1), from the state as the last byte left it; n is then the length of the history.
In a string s, s[i] is the byte at index i, counting from 0, and "s starts with p" means that the
first len(p) bytes of s are p. In the table, a label in parentheses such as (4), (6f) or (9a) names
the step or sub-step of section 6.1 that sets the variable.

| Name | At the start | Holds |
|---|---|---|
| `word_start` | 0 | the history index of the current word's first byte; read only while wl > 0 |
| `cur_word` | empty | the first 20 bytes of the current word, as lower() makes them; read only while wl <= 20 |
| `clause_start` | true | false after a word ends (6f), true after `.` `?` `!` `:` `;` (7), an empty line or a speaker line (9) |
| `last_end` | none | the history index of the byte that ended the latest word (6e) |
| `syl` | 0 | the vowel groups begun in the line so far, at most 15 |
| `prev_vowel` | false | whether the previous byte was a vowel |
| `speech_lower` | false | whether, since the last empty line, a line began with a lower-case letter while lsb >= 2 (4) |
| `speech_long` | false | whether, since the last empty line, a line other than the first ended with 50 bytes or more (9b) |
| `prev_speech_prose` | false | speech_lower or speech_long as they stood at the latest empty line that arrived while lsb >= 3 (9a) |
| `prev_speech_line_len` | 0 | L of the latest line that was not the first since an empty line (9b); 0 after an empty line |
| `last_speech_end_len` | 0 | prev_speech_line_len as it stood at the latest empty line (9a) |
| `spk1`, `spk2` | empty | the last two speaker lines (9b), each with its newline; spk1 is the later |
| `fol_pair`, `fol_single` | none | history indexes, or none, found at step 6c |
| `speakers` | empty | a list of at most 16 strings |
| `names` | empty | a list of at most 32 strings |
| `recent` | empty | a list of at most 128 strings |
| `ring` | empty | the last 256 word records |

**The lists.** `speakers`, `names` and `recent` hold byte strings, the most recently pushed first
(the front). To push a string s onto a list that holds at most C strings, where C is 16, 32 and 128
for the three lists:

```
if the list holds a string equal to s (the same length and the same bytes): remove that string
else if the list holds C strings: remove the last one
put s at the front
```

A speaker line is pushed as it stands, 2 to 32 bytes long with its newline, so two speaker lines are
equal only if they match in case as well. A word is pushed as lower() makes it, 3 to 20 bytes long.
Nothing else is ever pushed.

**The words of spk1** are the maximal runs of word bytes in spk1, with its last two bytes (the colon
and the newline) cut off, that are 3 to 20 bytes long, first run first, each as lower() makes it.
They are pushed onto `names` one at a time, in that order. There are none while spk1 is empty.

**The ring** holds the 256 most recent word records, or all of them if there are fewer. A record is
the three numbers (prev, cur, end) of step 6a, one for every word that has ended, whatever its
length. It is added at step 6d; if the ring then holds more than 256 records, the oldest is dropped.

**The follower candidates** are found at step 6c, with prev, cur, wl and first_up as they stand at
the start of step 6 and in the ring as it stands before step 6d adds this word's record:

```
fol_pair = none ; fol_single = none
for each record (a, c, e) of the ring, newest first:
    if c = cur:
        if fol_pair is none and prev != 0 and a = prev:    fol_pair = e
        if fol_single is none and (wl >= 4 or first_up):   fol_single = e
        if both are set: stop
```

Both are set to none again at the next word end, and keep their values until then.

**rb and rq.** Let col = n - line_start, and let pref be the col bytes h[line_start..n-1] of the
line so far. The rules below are tried in order, and the first that gives a byte ch decides:
rb = ch + 1, and rq is the number the rule names. A rule that does not apply, or that finds nothing
to give, gives no byte, and the next rule is tried; if no rule gives a byte, rb = 0 and rq = 0. If
lsb = 0 only the speaker rule is tried. If lsb > 0 the phrase rule, the names rule and the recent
rule are tried, in that order.

The speaker rule (lsb = 0; rq is 1, 2 or 3). If col >= 32, or no ch is given below, it gives no
byte:

```
if col = 0:
    if spk2 is not empty:  ch = spk2[0] and rq = 1
if 0 < col < 32:
    cnt = 0 ; other = none
    for each string s of speakers, front first:
        if s is longer than col and starts with pref:
            cnt = cnt + 1                               every match counts, spk1 and spk2 too
            if other is none and s is not equal to spk1:  other = s[col]
    if spk2 is longer than col and starts with pref:       ch = spk2[col]
    else if other is not none:                             ch = other
    else if spk1 is longer than col and starts with pref:  ch = spk1[col]
    if a ch was given:  rq = 3 if cnt <= 1, else 2
```

The phrase rule (lsb > 0; rq is 4 or 5) applies only if last_end is not none and
off = n - last_end is from 1 to 14:

```
sub = h[last_end..n-1]                  the off bytes from the byte that ended the latest word on
for each of fol_pair, fol_single, in this order:
    skip it if it is none, and skip fol_single if off = 1
    c = the history index it holds
    if lower(h[c+i]) = lower(sub[i]) for every i from 0 to off - 1:
        ch = h[c + off]                 (c is before last_end, so c + off < n)
        if wl >= 1 and not (wl >= 2 and ups = wl):  ch = lower(ch)
        rq = 4 if off = 1, else 5 ; the rule gives ch, and no later candidate is tried
```

The names rule and the recent rule (lsb > 0; rq is 6 to 10) apply only if wl is from 1 to 20. Let
part be the first wl bytes of cur_word:

```
all_up = (wl >= 2 and ups = wl)
strict = (clause_start is false and word_start > line_start)
named  = first_up and (wl >= 3 or (strict and (wl >= 2 or part[0] is neither `i` nor `o`)))

names rule, if named:
    for each string w of names, front first:
        if w is longer than wl and starts with part:
            ch = w[wl], or upper(w[wl]) if all_up
            rq = 6 if wl = 1, 7 if wl = 2, 8 if wl >= 3
            the rule gives ch, and no later string is tried

recent rule, if wl >= 3:
    cnt = the number of strings of recent that are longer than wl and start with part
    top = the first of them, front first
    if cnt >= 1 and (wl >= 4 or cnt = 1):
        ch = top[wl], or upper(top[wl]) if all_up
        rq = 9 if wl = 3, 10 if wl >= 4
```

**vp** is the number on the first line of this list whose condition holds:

```
0   if lsb = 0
3   if lsb = 1 and prev_speech_prose
1   if lsb = 1 and 1 <= last_speech_end_len <= 28
2   if lsb = 1
7   if lsb >= 2 and (speech_lower or speech_long) and prev_speech_line_len >= 46
6   if lsb >= 2 and (speech_lower or speech_long)
5   if lsb >= 2 and prev_speech_line_len >= 32
4   if lsb >= 2
```

**syl** is syl.

## 7. A class map

| Bytes | Content |
|---|---|
| 1 | the number of classes |
| 1 | the class of every word not listed |
| 4 | E, the number of entries, little-endian |
| 5 x E | for each entry: a word's hash (the w0 of section 6 when the word ended), little-endian, then its class |

## 8. The state maps

| Bytes | Content |
|---|---|
| 8 | z_0, z_1, z_2, z_3, two bytes each, little-endian. The levels end at the first 0 |
| ... | for each level in order: E, the number of entries that follow, four bytes little-endian; then E entries |

An entry is two variable-length numbers, a gap and a state. A variable-length number is read seven
bits at a time, least significant group first; a byte of 128 or more means another byte follows.
Every position of a level's table starts at z_l. Keep a position, starting at 0; for each entry add
the gap to the position and set that position of the table to the state. Level 0's table has
256 x 256 positions, in the order of the index in section 6.3; level l's has
(z_(l-1) + 1) x (z_(l-1) + 1).

## 9. What a second decoder shows

If a decoder written from this page turns an archive back into the original file, then the
archive's size is a true code length for that file under a model that learned from nothing but the
bytes before each one. The frozen measurements `abacus eval` reports use the same stages and atoms
with the counting switched off past the training text; they are covered by the round trip `eval`
itself performs, and by this page only so far as the two share their arithmetic.
