import YtVerif.Windows

/-! Design layer 1: `video_filter` picks one transcript per video
(`VideoFilter._select`). The input list is already in SQL/priority order. -/
namespace YtVerif.Selection

open Windows (Seg)

/-- One stored transcript version; `segs` holds its non-blank parts in `start` order. -/
structure Version where
  video : Nat
  prio : Nat
  segs : List Seg
  deriving DecidableEq, Repr

/-- The `seen` loop of `_select`: skip chosen videos and versions without text. -/
def go (seen : List Nat) : List Version → List Version
  | [] => []
  | v :: vs =>
    if v.video ∈ seen then go seen vs
    else if v.segs = [] then go seen vs
    else v :: go (v.video :: seen) vs

def select (vs : List Version) : List Version := go [] vs

theorem go_sound (seen : List Nat) (vs : List Version) :
    ∀ o ∈ go seen vs, o ∈ vs ∧ o.segs ≠ [] ∧ o.video ∉ seen := by
  induction vs generalizing seen with
  | nil => simp [go]
  | cons v vs ih =>
    intro o ho
    rw [go] at ho
    split at ho
    · obtain ⟨h1, h2, h3⟩ := ih seen o ho
      exact ⟨List.mem_cons_of_mem _ h1, h2, h3⟩
    · split at ho
      · obtain ⟨h1, h2, h3⟩ := ih seen o ho
        exact ⟨List.mem_cons_of_mem _ h1, h2, h3⟩
      · rcases List.mem_cons.1 ho with rfl | ho
        · exact ⟨by simp, by assumption, by assumption⟩
        · obtain ⟨h1, h2, h3⟩ := ih _ o ho
          exact ⟨List.mem_cons_of_mem _ h1, h2, fun h => h3 (List.mem_cons_of_mem _ h)⟩

/-- At most one transcript per video: the precondition search relies on. -/
theorem go_nodup (seen : List Nat) (vs : List Version) :
    ((go seen vs).map (·.video)).Nodup := by
  induction vs generalizing seen with
  | nil => simp [go]
  | cons v vs ih =>
    rw [go]; split
    · exact ih seen
    · split
      · exact ih seen
      · rw [List.map_cons, List.nodup_cons]
        refine ⟨fun h => ?_, ih _⟩
        obtain ⟨o, ho, hv⟩ := List.mem_map.1 h
        exact (go_sound _ _ o ho).2.2 (by simp [hv])

/-- No video with a usable version is lost. -/
theorem go_complete (seen : List Nat) (vs : List Version) :
    ∀ v ∈ vs, v.segs ≠ [] → v.video ∉ seen → ∃ o ∈ go seen vs, o.video = v.video := by
  induction vs generalizing seen with
  | nil => simp
  | cons w vs ih =>
    intro v hv hs hn
    rw [go]; split
    · rename_i hw
      rcases List.mem_cons.1 hv with rfl | hv
      · exact absurd hw hn
      · exact ih seen v hv hs hn
    · split
      · rename_i he
        rcases List.mem_cons.1 hv with rfl | hv
        · exact absurd he hs
        · exact ih seen v hv hs hn
      · by_cases h : v.video = w.video
        · exact ⟨w, by simp, h.symm⟩
        · rcases List.mem_cons.1 hv with rfl | hv
          · exact absurd rfl h
          · obtain ⟨o, ho, hov⟩ := ih (w.video :: seen) v hv hs (by simp [h, hn])
            exact ⟨o, List.mem_cons_of_mem _ ho, hov⟩

/-- With versions listed by priority, the chosen one has the best usable priority. -/
theorem go_best (seen : List Nat) (vs : List Version)
    (hs : vs.Pairwise (fun a b => a.video = b.video → a.prio ≤ b.prio)) :
    ∀ o ∈ go seen vs, ∀ v ∈ vs, v.video = o.video → v.segs ≠ [] → o.prio ≤ v.prio := by
  induction vs generalizing seen with
  | nil => simp [go]
  | cons w vs ih =>
    obtain ⟨hw, htail⟩ := List.pairwise_cons.1 hs
    intro o ho v hv hvid hne
    rw [go] at ho
    split at ho
    · rename_i hseen
      rcases List.mem_cons.1 hv with rfl | hv
      · exact absurd (hvid ▸ hseen) (go_sound _ _ o ho).2.2
      · exact ih seen htail o ho v hv hvid hne
    · split at ho
      · rename_i he
        rcases List.mem_cons.1 hv with rfl | hv
        · exact absurd he hne
        · exact ih seen htail o ho v hv hvid hne
      · rcases List.mem_cons.1 ho with rfl | ho
        · rcases List.mem_cons.1 hv with rfl | hv
          · exact Nat.le_refl _
          · exact hw v hv hvid.symm
        · have hno := (go_sound _ _ o ho).2.2
          rcases List.mem_cons.1 hv with rfl | hv
          · exact absurd (by simp [hvid]) hno
          · exact ih _ htail o ho v hv hvid hne

end YtVerif.Selection
