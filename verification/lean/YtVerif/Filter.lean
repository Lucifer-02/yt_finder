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

/-- What the Python loop keeps from one run. -/
def keep (run : List α) : List α := if 3 ≤ run.length then run.take 1 else run

def collapsedOf (run : List α) : Nat := if 3 ≤ run.length then run.length - 1 else 0

def collapse (key : α → κ) (l : List α) : List α := (groups key l).flatMap keep

/-- Markers are removed first, then long runs are collapsed. -/
def filter (key : α → κ) (marker : α → Bool) (l : List α) : List α :=
  collapse key (l.filter (fun x => !marker x))

def dropped (marker : α → Bool) (l : List α) : Nat := l.countP marker

def collapsed (key : α → κ) (marker : α → Bool) (l : List α) : Nat :=
  ((groups key (l.filter (fun x => !marker x))).map collapsedOf).sum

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

theorem keep_sublist (run : List α) : (keep run).Sublist run := by
  unfold keep; split
  · exact List.take_sublist ..
  · exact List.Sublist.refl _

private theorem flatMap_sublist (gs : List (List α)) : (gs.flatMap keep).Sublist gs.flatten := by
  induction gs with
  | nil => simp
  | cons g gs ih => simpa using (keep_sublist g).append ih

private theorem collapse_sublist (key : α → κ) (l : List α) : (collapse key l).Sublist l := by
  have := flatMap_sublist (groups key l)
  rwa [groups_flatten] at this

/-- The filter only removes segments: nothing is invented or reordered. -/
theorem filter_sublist (key : α → κ) (marker : α → Bool) (l : List α) :
    (filter key marker l).Sublist l :=
  (collapse_sublist key _).trans List.filter_sublist

private theorem collapse_count (key : α → κ) (l : List α) :
    (collapse key l).length + ((groups key l).map collapsedOf).sum = l.length := by
  have run_count : ∀ run : List α, (keep run).length + collapsedOf run = run.length := by
    intro run; unfold keep collapsedOf
    by_cases h : 3 ≤ run.length
    · simp [h]; omega
    · simp [h]
  have aux : ∀ gs : List (List α),
      (gs.flatMap keep).length + (gs.map collapsedOf).sum = gs.flatten.length := by
    intro gs
    induction gs with
    | nil => rfl
    | cons g gs ih =>
      have := run_count g
      simp only [List.flatMap_cons, List.map_cons, List.sum_cons, List.flatten_cons,
        List.length_append]
      omega
  have := aux (groups key l)
  rwa [groups_flatten] at this

/-- The two logged counters account for every removed segment. -/
theorem counts_conserved (key : α → κ) (marker : α → Bool) (l : List α) :
    (filter key marker l).length + dropped marker l + collapsed key marker l = l.length := by
  have h := collapse_count key (l.filter (fun x => !marker x))
  have split := List.length_eq_countP_add_countP marker (l := l)
  rw [← List.countP_eq_length_filter] at h
  have : l.countP (fun x => !marker x) = l.countP (fun x => decide ¬marker x = true) := by
    apply List.countP_congr; intro x _; simp
  unfold filter dropped collapsed
  omega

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
theorem no_marker_in_output (key : α → κ) (marker : α → Bool) (l : List α) :
    ∀ x ∈ filter key marker l, marker x = false := by
  intro x hx
  have := (collapse_sublist key _).subset hx
  simpa using (List.mem_filter.1 this).2

/-! ## No long run survives, so a second pass changes nothing -/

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
    Const key (keep g) ∧ (keep g).length ≤ 2 := by
  unfold keep; split
  · refine ⟨⟨?_, fun a ha b hb => h.2 a (List.mem_of_mem_take ha) b (List.mem_of_mem_take hb)⟩, ?_⟩
    · cases g with
      | nil => exact absurd rfl h.1
      | cons => simp
    · simp; omega
  · exact ⟨h, by omega⟩

private theorem keep_mem (g : List α) : ∀ a ∈ keep g, a ∈ g :=
  fun _ ha => (keep_sublist g).subset ha

private theorem separated_keep (key : α → κ) (gs : List (List α)) (hs : Separated key gs) :
    Separated key (gs.map keep) := by
  induction gs with
  | nil => trivial
  | cons g gs ih =>
    cases gs with
    | nil => trivial
    | cons h t =>
      exact ⟨fun a ha b hb => hs.1 a (keep_mem g a ha) b (keep_mem h b hb), ih hs.2⟩

private theorem groups_collapse (key : α → κ) (l : List α) :
    groups key (collapse key l) = (groups key l).map keep := by
  unfold collapse
  rw [List.flatMap_def]
  apply groups_of_runs
  · intro g hg
    obtain ⟨r, hr, rfl⟩ := List.mem_map.1 hg
    exact (keep_const key r (group_const key l r hr)).1
  · exact separated_keep key _ (groups_separated key l)

/-- Never three identical segments in a row. -/
theorem no_long_run (key : α → κ) (marker : α → Bool) (l : List α) :
    ∀ g ∈ groups key (filter key marker l), g.length ≤ 2 := by
  intro g hg
  rw [filter, groups_collapse] at hg
  obtain ⟨r, hr, rfl⟩ := List.mem_map.1 hg
  exact (keep_const key r (group_const key _ r hr)).2

theorem idempotent (key : α → κ) (marker : α → Bool) (l : List α) :
    filter key marker (filter key marker l) = filter key marker l := by
  have clean : (filter key marker l).filter (fun x => !marker x) = filter key marker l := by
    rw [List.filter_eq_self]
    intro x hx; simp [no_marker_in_output key marker l x hx]
  have same : ∀ gs : List (List α), (∀ g ∈ gs, g.length ≤ 2) → gs.flatMap keep = gs.flatten := by
    intro gs
    induction gs with
    | nil => simp
    | cons g gs ih =>
      intro h
      have hg := h g (by simp)
      have : keep g = g := by unfold keep; rw [if_neg (by omega)]
      simp [this, ih (fun x hx => h x (by simp [hx]))]
  conv => lhs; unfold filter
  rw [show (collapse key (l.filter fun x => !marker x)) = filter key marker l from rfl, clean]
  unfold collapse
  rw [same _ (no_long_run key marker l), groups_flatten]

end YtVerif.Filter
