/-! Model of `windows_for_video` (`video_search/documents.py`).
Times are integers: floating-point rounding is outside this model. -/
namespace YtVerif.Windows

structure Seg where
  start : Int
  dur : Int
  deriving DecidableEq, Repr

/-- `(anchor, group)` per window; `anchor` is the previous anchor. -/
def windows (w s : Int) : Int → List Seg → List (Int × List Seg)
  | _, [] => []
  | anchor, x :: rest =>
    if x.start < anchor + s then windows w s anchor rest
    else (x.start, (x :: rest).takeWhile (fun y => y.start < x.start + w))
      :: windows w s x.start rest

variable {w s : Int}

/-- Anchors advance by at least one stride. -/
theorem anchor_lower_bound (hs : 0 < s) (l : List Seg) (a : Int) :
    ∀ o ∈ windows w s a l, a + s ≤ o.1 := by
  induction l generalizing a with
  | nil => simp [windows]
  | cons x rest ih =>
    rw [windows]; split
    · exact ih a
    · intro o ho
      rcases List.mem_cons.1 ho with rfl | ho
      · simp; omega
      · have := ih x.start o ho; omega

theorem anchors_spaced (hs : 0 < s) (l : List Seg) (a : Int) :
    (windows w s a l).Pairwise (fun p q => p.1 + s ≤ q.1) := by
  induction l generalizing a with
  | nil => simp [windows]
  | cons x rest ih =>
    rw [windows]; split
    · exact ih a
    · exact List.pairwise_cons.2 ⟨anchor_lower_bound hs rest x.start, ih x.start⟩

/-- No window is empty, so Python's `max(...)` over the group cannot fail. -/
theorem group_nonempty (hw : 0 < w) (l : List Seg) (a : Int) :
    ∀ o ∈ windows w s a l, o.2 ≠ [] := by
  induction l generalizing a with
  | nil => simp [windows]
  | cons x rest ih =>
    rw [windows]; split
    · exact ih a
    · intro o ho
      rcases List.mem_cons.1 ho with rfl | ho
      · have : x.start < x.start + w := by omega
        simp [this]
      · exact ih _ o ho

private theorem takeWhile_all {α} (p : α → Bool) (l : List α) :
    ∀ x ∈ l.takeWhile p, p x = true := by
  induction l with
  | nil => simp
  | cons y ys ih =>
    rw [List.takeWhile_cons]; split
    · intro x hx
      rcases List.mem_cons.1 hx with rfl | hx
      · assumption
      · exact ih x hx
    · simp

/-- Nothing in a window starts a whole window after its anchor. -/
theorem group_bounded (l : List Seg) (a : Int) :
    ∀ o ∈ windows w s a l, ∀ y ∈ o.2, y.start < o.1 + w := by
  induction l generalizing a with
  | nil => simp [windows]
  | cons x rest ih =>
    rw [windows]; split
    · exact ih a
    · intro o ho y hy
      rcases List.mem_cons.1 ho with rfl | ho
      · have := takeWhile_all _ _ y hy
        simpa using this
      · exact ih _ o ho y hy

private theorem covered_aux (hs : 0 < s) (hsw : s ≤ w) (l : List Seg) (a : Int) :
    ∀ x ∈ l, x ∈ l.takeWhile (fun y : Seg => decide (y.start < a + w)) ∨
      ∃ o ∈ windows w s a l, x ∈ o.2 := by
  induction l generalizing a with
  | nil => simp
  | cons h rest ih =>
    intro x hx
    have hself : h.start < h.start + w := by omega
    rw [windows]; split
    · rename_i hskip
      have hin : decide (h.start < a + w) = true := by simp; omega
      rw [List.takeWhile_cons_of_pos (p := fun y : Seg => decide (y.start < a + w)) hin]
      rcases List.mem_cons.1 hx with rfl | hx
      · exact .inl (by simp)
      · rcases ih a x hx with h' | h'
        · exact .inl (List.mem_cons_of_mem _ h')
        · exact .inr h'
    · rcases List.mem_cons.1 hx with rfl | hx
      · exact .inr ⟨_, List.mem_cons_self .., by simp [hself]⟩
      · rcases ih h.start x hx with h' | ⟨o, ho, hxo⟩
        · refine .inr ⟨_, List.mem_cons_self .., ?_⟩
          rw [List.takeWhile_cons_of_pos (by simpa using hself)]
          exact List.mem_cons_of_mem _ h'
        · exact .inr ⟨o, List.mem_cons_of_mem _ ho, hxo⟩

/-- Every segment lands in some window. Sorting is NOT required, only `start ≥ 0`
(enforced by the SQLite schema) and `0 < s ≤ w` (`validate_windowing`). -/
theorem every_segment_covered (hs : 0 < s) (hsw : s ≤ w) (l : List Seg)
    (hpos : ∀ x ∈ l, 0 ≤ x.start) :
    ∀ x ∈ l, ∃ o ∈ windows w s (-s) l, x ∈ o.2 := by
  cases l with
  | nil => simp
  | cons h rest =>
    intro x hx
    have h0 : ¬ h.start < -s + s := by have := hpos h (by simp); omega
    have hself : h.start < h.start + w := by omega
    rw [windows, if_neg h0]
    rcases List.mem_cons.1 hx with rfl | hx
    · exact ⟨_, List.mem_cons_self .., by simp [hself]⟩
    · rcases covered_aux hs hsw rest h.start x hx with h' | ⟨o, ho, hxo⟩
      · refine ⟨_, List.mem_cons_self .., ?_⟩
        rw [List.takeWhile_cons_of_pos (by simpa using hself)]
        exact List.mem_cons_of_mem _ h'
      · exact ⟨o, List.mem_cons_of_mem _ ho, hxo⟩

end YtVerif.Windows
