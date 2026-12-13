import YtVerif

/-! Runs the proven models on test inputs. One request per line:
`<command> <ints…>`; one line of ints per reply. See `../differential.py`. -/
open YtVerif

/-- Reads `count` then `count` items. -/
def many {α} (f : List Int → α × List Int) : List Int → List α × List Int
  | [] => ([], [])
  | n :: rest =>
    let rec go : Nat → List Int → List α × List Int
      | 0, l => ([], l)
      | k + 1, l =>
        let (x, l) := f l
        let (xs, l) := go k l
        (x :: xs, l)
    go n.toNat rest

def pair : List Int → (Nat × Nat) × List Int
  | a :: b :: r => ((a.toNat, b.toNat), r)
  | _ => ((0, 0), [])

def runSplit : List Int → List Int
  | n :: limit :: search :: rest =>
    let entry : List Int → (Nat × List (Nat × Nat)) × List Int
      | low :: r => let (speech, r) := many pair r; ((low.toNat, speech), r)
      | [] => ((0, []), [])
    let table := (many entry rest).1
    let gap (w : List Nat) : Nat × Nat :=
      SplitAudio.pickGap search.toNat ((table.lookup (w.headD 0)).getD [])
    if h : search.toNat < limit.toNat then
      (SplitAudio.split limit.toNat search.toNat gap h (List.range n.toNat)).map
        (fun c => (c.length : Int))
    else [-1]
  | _ => [-1]

def runWindows : List Int → List Int
  | w :: s :: rest =>
    let seg : List Int → Windows.Seg × List Int
      | a :: d :: r => (⟨a, d⟩, r)
      | _ => (⟨0, 0⟩, [])
    (Windows.windows w s (-s) (many seg rest).1).flatMap fun (anchor, g) =>
      [anchor, (g.length : Int)] ++ g.flatMap (fun x => [x.start, x.dur])
  | _ => [-1]

def runFilter (args : List Int) : List Int :=
  let item : List Int → (Int × Int × Bool) × List Int
    | k :: i :: m :: r => ((k, i, m != 0), r)
    | _ => ((0, 0, false), [])
  let l := (many item args).1
  let key := fun x : Int × Int × Bool => x.1
  let marker := fun x : Int × Int × Bool => x.2.2
  [(Filter.dropped marker l : Int), (Filter.collapsed key marker l : Int)]
    ++ (Filter.filter key marker l).map (·.2.1)

def runMoments : List Int → List Int
  | top :: per :: rest =>
    let cand : List Int → Moments.Cand × List Int
      | v :: a :: b :: r => (⟨v.toNat, a, b⟩, r)
      | _ => (⟨0, 0, 0⟩, [])
    (Moments.loop top.toNat per.toNat [] (many cand rest).1).flatMap fun (v, ms) =>
      [(v : Int), (ms.length : Int)] ++ ms.flatMap (fun m => [m.start, m.stop])
  | _ => [-1]

def runCounts (args : List Int) : List Int :=
  let one : List Int → Counts.Outcome × List Int
    | o :: r =>
      (match o with
        | 0 => .cached | 1 => .indexed | 2 => .unavailable | 3 => .failed | _ => .blocked, r)
    | [] => (.cached, [])
  let l := (many one args).1
  let c := Counts.run l
  [c.cached, c.indexed, c.unavailable, c.errors, c.blocked, Counts.deferred l].map Int.ofNat

/-- A list of `(start, dur)` pairs prefixed by its length. -/
def segments : List Int → List Windows.Seg × List Int :=
  many fun
    | a :: d :: r => (⟨a, d⟩, r)
    | _ => (⟨0, 0⟩, [])

def runSelect (args : List Int) : List Int :=
  let one : List Int → Selection.Version × List Int
    | v :: p :: r => let (s, r) := segments r; (⟨v.toNat, p.toNat, s⟩, r)
    | _ => (⟨0, 0, []⟩, [])
  (Selection.select (many one args).1).flatMap fun v =>
    [(v.video : Int), (v.prio : Int), (v.segs.length : Int)] ++ v.segs.map (·.start)

def runBisect : List Int → List Int
  | x :: n :: rest => [(Bisect.bisect (rest.take n.toNat) x : Int)]
  | _ => [-1]

def runSearch : List Int → List Int
  | w :: s :: top :: per :: rest =>
    let video : List Int → Search.Video Int × List Int
      | i :: tag :: r => let (g, r) := segments r; (⟨i.toNat, g, tag⟩, r)
      | _ => (⟨0, [], 0⟩, [])
    let score : List Int → ((Nat × Int) × Int) × List Int
      | v :: a :: q :: r => (((v.toNat, a), q), r)
      | _ => (((0, 0), 0), [])
    let (vs, rest) := many video rest
    let table := (many score rest).1
    let of (c : Moments.Cand) := (table.lookup (c.video, c.start)).getD 0
    let rank : Search.Ranker := fun _ cs =>
      (cs.filter (fun c => 0 < of c)).mergeSort (fun a b => of b ≤ of a)
    (Search.search w s top.toNat per.toNat rank vs).flatMap fun r =>
      [(r.video : Int), r.extra, (r.moments.length : Int)]
        ++ r.moments.flatMap (fun m => [m.start, m.stop])
  | _ => [-1]

def runAccepts (args : List Int) : List Int :=
  let video : List Int → Search.Video Int × List Int
    | i :: tag :: r => let (g, r) := segments r; (⟨i.toNat, g, tag⟩, r)
    | _ => (⟨0, [], 0⟩, [])
  [if Search.accepts (many video args).1 then 1 else 0]

def handle (line : String) : String :=
  match line.trimAscii.toString.splitOn " " with
  | cmd :: args =>
    let ints := args.filterMap String.toInt?
    let out := match cmd with
      | "split" => runSplit ints
      | "windows" => runWindows ints
      | "filter" => runFilter ints
      | "moments" => runMoments ints
      | "counts" => runCounts ints
      | "select" => runSelect ints
      | "bisect" => runBisect ints
      | "search" => runSearch ints
      | "accepts" => runAccepts ints
      | _ => [-1]
    " ".intercalate (out.map toString)
  | [] => ""

partial def main : IO Unit := do
  let line ← (← IO.getStdin).getLine
  if line.isEmpty then return
  IO.println (handle line)
  main
