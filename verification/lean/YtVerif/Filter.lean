/-! Model of `filter_hallucinations` (`transcript_collector/engines/whisper.py`).
`key` stands for `_normalize(segment.text)`, `marker` for the substring test on that key. -/
namespace YtVerif.Filter

variable {α κ : Type} [DecidableEq κ]

/-- `itertools.groupby`: maximal runs of consecutive equal keys. -/
def groups (key : α → κ) : List α → List (List α)
  | [] => []
  | x :: xs =>
    match groups key xs with
    | (y :: ys) :: rest =>
      if key x = key y then (x :: y :: ys) :: rest else [x] :: (y :: ys) :: rest
    | g => [x] :: g

def isMarker (marker : α → Bool) : List α → Bool
  | [] => false
  | x :: _ => marker x

/-- What the Python loop body keeps from one run. -/
def keep (marker : α → Bool) (run : List α) : List α :=
  if isMarker marker run then [] else if 3 ≤ run.length then run.take 1 else run

def droppedOf (marker : α → Bool) (run : List α) : Nat :=
  if isMarker marker run then run.length else 0

def collapsedOf (marker : α → Bool) (run : List α) : Nat :=
  if isMarker marker run then 0 else if 3 ≤ run.length then run.length - 1 else 0

def filter (key : α → κ) (marker : α → Bool) (l : List α) : List α :=
  (groups key l).flatMap (keep marker)

def dropped (key : α → κ) (marker : α → Bool) (l : List α) : Nat :=
  ((groups key l).map (droppedOf marker)).sum

def collapsed (key : α → κ) (marker : α → Bool) (l : List α) : Nat :=
  ((groups key l).map (collapsedOf marker)).sum

/-! ## Properties that hold -/

theorem groups_flatten (key : α → κ) (l : List α) : (groups key l).flatten = l := by
  induction l with
  | nil => rfl
  | cons x xs ih =>
    rw [groups]; split
    · rename_i y ys rest heq
      rw [heq] at ih
      split <;> simp_all
    · simp [ih]

theorem keep_sublist (marker : α → Bool) (run : List α) : (keep marker run).Sublist run := by
  unfold keep; split
  · exact List.nil_sublist _
  · split
    · exact List.take_sublist ..
    · exact List.Sublist.refl _

private theorem flatMap_sublist (f : List α → List α) (hf : ∀ r, (f r).Sublist r)
    (gs : List (List α)) : (gs.flatMap f).Sublist gs.flatten := by
  induction gs with
  | nil => simp
  | cons g gs ih => simpa using (hf g).append ih

/-- The filter only removes segments: nothing is invented or reordered. -/
theorem filter_sublist (key : α → κ) (marker : α → Bool) (l : List α) :
    (filter key marker l).Sublist l := by
  have := flatMap_sublist (keep marker) (keep_sublist marker) (groups key l)
  rwa [groups_flatten] at this

private theorem run_count (marker : α → Bool) (run : List α) :
    (keep marker run).length + droppedOf marker run + collapsedOf marker run = run.length := by
  unfold keep droppedOf collapsedOf
  cases isMarker marker run
  · by_cases h : 3 ≤ run.length
    · simp [h]; omega
    · simp [h]
  · simp

/-- The two logged counters account for every removed segment. -/
theorem counts_conserved (key : α → κ) (marker : α → Bool) (l : List α) :
    (filter key marker l).length + dropped key marker l + collapsed key marker l
      = l.length := by
  have aux : ∀ gs : List (List α),
      (gs.flatMap (keep marker)).length + (gs.map (droppedOf marker)).sum
        + (gs.map (collapsedOf marker)).sum = gs.flatten.length := by
    intro gs
    induction gs with
    | nil => rfl
    | cons g gs ih =>
      have := run_count marker g
      simp only [List.flatMap_cons, List.map_cons, List.sum_cons, List.flatten_cons,
        List.length_append]
      omega
  have := aux (groups key l)
  rwa [groups_flatten] at this

private theorem group_const (key : α → κ) (l : List α) :
    ∀ g ∈ groups key l, g ≠ [] ∧ ∀ a ∈ g, ∀ b ∈ g, key a = key b := by
  induction l with
  | nil => simp [groups]
  | cons x xs ih =>
    rw [groups]; split
    · rename_i y ys rest heq
      rw [heq] at ih
      split
      · rename_i hxy
        intro g hg
        rcases List.mem_cons.1 hg with rfl | hg
        · have h := (ih (y :: ys) (by simp)).2
          have hx : ∀ a ∈ x :: y :: ys, key a = key y := by
            intro a ha
            rcases List.mem_cons.1 ha with rfl | ha
            · exact hxy
            · exact h a ha y (by simp)
          exact ⟨by simp, fun a ha b hb => (hx a ha).trans (hx b hb).symm⟩
        · exact ih g (by simp [hg])
      · intro g hg
        rcases List.mem_cons.1 hg with rfl | hg
        · simp
        · exact ih g hg
    · intro g hg
      rcases List.mem_cons.1 hg with rfl | hg
      · simp
      · exact ih g hg

/-- No kept segment is a known marker. -/
theorem no_marker_in_output (key : α → κ) (marker : α → Bool)
    (hm : ∀ a b, key a = key b → marker a = marker b) (l : List α) :
    ∀ x ∈ filter key marker l, marker x = false := by
  intro x hx
  obtain ⟨g, hg, hxg⟩ := List.mem_flatMap.1 hx
  unfold keep at hxg
  split at hxg
  · simp at hxg
  · rename_i hnm
    have hxg' : x ∈ g := by
      split at hxg
      · exact List.mem_of_mem_take hxg
      · exact hxg
    cases g with
    | nil => simp at hxg'
    | cons y ys =>
      have := (group_const key l _ hg).2 x hxg' y (by simp)
      rw [hm x y this]
      simpa [isMarker] using hnm

/-! ## A property that does NOT hold, although the docstring suggests it -/

private def demo : List Nat := [1, 1, 0, 1, 1]

/-- `0` is a marker. Removing it glues two short runs into a run of four repeats. -/
theorem repeats_survive_around_marker :
    filter id (· == 0) demo = [1, 1, 1, 1] := by decide

/-- Consequently a second pass removes more: the filter is not idempotent. -/
theorem not_idempotent :
    filter id (· == 0) (filter id (· == 0) demo) ≠ filter id (· == 0) demo := by decide

/-! ## Proposed fix: remove markers first, then collapse -/

def fixed (key : α → κ) (marker : α → Bool) (l : List α) : List α :=
  filter key (fun _ => false) (l.filter (fun x => !marker x))

/-- Adjacent runs have different keys. -/
private def Separated (key : α → κ) : List (List α) → Prop
  | g :: h :: rest => (∀ a ∈ g, ∀ b ∈ h, key a ≠ key b) ∧ Separated key (h :: rest)
  | _ => True

private def Const (key : α → κ) (g : List α) : Prop := g ≠ [] ∧ ∀ a ∈ g, ∀ b ∈ g, key a = key b

private theorem groups_separated (key : α → κ) (l : List α) : Separated key (groups key l) := by
  induction l with
  | nil => simp [groups, Separated]
  | cons x xs ih =>
    have hc := group_const key xs
    rw [groups]; split
    · rename_i y ys rest heq
      rw [heq] at ih hc
      split
      · rename_i hxy
        cases rest with
        | nil => simp [Separated]
        | cons h t =>
          refine ⟨?_, ih.2⟩
          intro a ha b hb
          have : key a = key y := by
            rcases List.mem_cons.1 ha with rfl | ha
            · exact hxy
            · exact (hc (y :: ys) (by simp)).2 a ha y (by simp)
          rw [this]; exact ih.1 y (by simp) b hb
      · rename_i hxy
        refine ⟨?_, ih⟩
        intro a ha b hb
        rw [List.mem_singleton.1 ha, (hc (y :: ys) (by simp)).2 b hb y (by simp)]
        exact hxy
    · rename_i g hg
      -- the recursive result can only be `[]` here: runs are never empty
      cases h : groups key xs with
      | nil => simp [Separated]
      | cons r rest =>
        cases r with
        | nil => exact absurd rfl (hc [] (by simp [h])).1
        | cons y ys => exact absurd h (hg y ys rest)

/-- `groupby` recovers separated constant runs from their concatenation. -/
private theorem groups_of_runs (key : α → κ) (gs : List (List α))
    (hc : ∀ g ∈ gs, Const key g) (hs : Separated key gs) : groups key gs.flatten = gs := by
  induction gs with
  | nil => rfl
  | cons g gs ih =>
    have htail : Separated key gs := by
      cases gs with
      | nil => trivial
      | cons h t => exact hs.2
    have ih := ih (fun h hh => hc h (by simp [hh])) htail
    have run : ∀ r : List α, Const key r → (∀ a ∈ r, ∀ h t, gs = h :: t → ∀ b ∈ h, key a ≠ key b) →
        groups key (r ++ gs.flatten) = r :: gs := by
      intro r
      induction r with
      | nil => intro h; exact absurd rfl h.1
      | cons x xs ihr =>
        intro hr hsep
        rw [List.cons_append, groups]
        cases xs with
        | nil =>
          rw [List.nil_append, ih]
          cases gs with
          | nil => rfl
          | cons h t =>
            have := hc h (by simp)
            cases h with
            | nil => exact absurd rfl this.1
            | cons y ys =>
              have := hsep x (by simp) _ _ rfl y (by simp)
              simp [this]
        | cons z zs =>
          rw [ihr ⟨by simp, fun a ha b hb => hr.2 a (by simp [ha]) b (by simp [hb])⟩
            (fun a ha => hsep a (by simp [ha]))]
          have : key x = key z := hr.2 x (by simp) z (by simp)
          simp [this]
    rw [List.flatten_cons]
    apply run g (hc g (by simp))
    intro a ha h t ht b hb
    subst ht
    exact hs.1 a ha b hb

private theorem keep_const (key : α → κ) (g : List α) (h : Const key g) :
    Const key (keep (fun _ => false) g) ∧ (keep (fun _ => false) g).length ≤ 2 := by
  have hm : isMarker (fun _ : α => false) g = false := by cases g <;> rfl
  unfold keep; rw [hm]; simp only [Bool.false_eq_true, if_false]
  split
  · refine ⟨⟨?_, fun a ha b hb => h.2 a (List.mem_of_mem_take ha) b (List.mem_of_mem_take hb)⟩, ?_⟩
    · cases g with
      | nil => exact absurd rfl h.1
      | cons => simp
    · simp; omega
  · exact ⟨h, by omega⟩

private theorem keep_mem (g : List α) : ∀ a ∈ keep (fun _ => false) g, a ∈ g :=
  fun _ ha => (keep_sublist _ g).subset ha

private theorem separated_keep (key : α → κ) (gs : List (List α)) (hs : Separated key gs) :
    Separated key (gs.map (keep (fun _ => false))) := by
  induction gs with
  | nil => trivial
  | cons g gs ih =>
    cases gs with
    | nil => trivial
    | cons h t =>
      exact ⟨fun a ha b hb => hs.1 a (keep_mem g a ha) b (keep_mem h b hb), ih hs.2⟩

private theorem groups_collapse (key : α → κ) (l : List α) :
    groups key (filter key (fun _ => false) l) = (groups key l).map (keep (fun _ => false)) := by
  unfold filter
  rw [List.flatMap_def]
  apply groups_of_runs
  · intro g hg
    obtain ⟨r, hr, rfl⟩ := List.mem_map.1 hg
    exact (keep_const key r (group_const key l r hr)).1
  · exact separated_keep key _ (groups_separated key l)

/-- The fixed filter never leaves three identical segments in a row. -/
theorem fixed_no_long_run (key : α → κ) (marker : α → Bool) (l : List α) :
    ∀ g ∈ groups key (fixed key marker l), g.length ≤ 2 := by
  intro g hg
  rw [fixed, groups_collapse] at hg
  obtain ⟨r, hr, rfl⟩ := List.mem_map.1 hg
  exact (keep_const key r (group_const key _ r hr)).2

end YtVerif.Filter
