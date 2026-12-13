/-! Model of the accounting in `_index_videos` (`transcript_collector/pipeline.py`).
Assumes each processed video ends in exactly one outcome; the differential test checks
that assumption against the real code paths. -/
namespace YtVerif.Counts

inductive Outcome | cached | indexed | unavailable | failed | blocked
  deriving DecidableEq, Repr

structure Counts where
  cached : Nat := 0
  indexed : Nat := 0
  unavailable : Nat := 0
  errors : Nat := 0
  blocked : Nat := 0

def add (o : Outcome) (c : Counts) : Counts :=
  match o with
  | .cached => { c with cached := c.cached + 1 }
  | .indexed => { c with indexed := c.indexed + 1 }
  | .unavailable => { c with unavailable := c.unavailable + 1 }
  | .failed => { c with errors := c.errors + 1 }
  | .blocked => { c with errors := c.errors + 1, blocked := c.blocked + 1 }

def run : List Outcome → Counts
  | [] => {}
  | o :: os => add o (if o = .blocked then {} else run os)

def Counts.done (c : Counts) : Nat := c.cached + c.indexed + c.unavailable + c.errors

def deferred (l : List Outcome) : Nat := l.length - (run l).done

private theorem done_add (o c) : (add o c).done = c.done + 1 := by
  cases o <;> simp [add, Counts.done] <;> omega

theorem done_le (l : List Outcome) : (run l).done ≤ l.length := by
  induction l with
  | nil => simp [run, Counts.done]
  | cons o os ih =>
    rw [run, done_add, List.length_cons]; split
    · simp [Counts.done]
    · omega

/-- `deferred` never underflows: the four counters and `deferred` partition `listed`. -/
theorem partition (l : List Outcome) : (run l).done + deferred l = l.length := by
  have := done_le l; unfold deferred; omega

/-- Without a source block nothing is deferred. -/
theorem no_block_no_deferred (l : List Outcome) (h : .blocked ∉ l) : deferred l = 0 := by
  have : (run l).done = l.length := by
    induction l with
    | nil => rfl
    | cons o os ih =>
      simp only [List.mem_cons, not_or] at h
      rw [run, done_add, if_neg (Ne.symm h.1), ih h.2, List.length_cons]
  unfold deferred; omega

/-- A source block stops the loop, so it is counted at most once. -/
theorem blocked_at_most_once (l : List Outcome) : (run l).blocked ≤ 1 := by
  induction l with
  | nil => simp [run]
  | cons o os ih => rw [run]; cases o <;> simp [add, ih]

end YtVerif.Counts
