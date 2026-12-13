import YtVerif.Windows

/-! `_focus_spans` cuts a moment's segments with `bisect_left`, which is only correct
on lists sorted by `start`: a precondition of search's input contract. -/
namespace YtVerif.Bisect

open Windows (Seg)

/-- CPython's `bisect_left`, with fuel to keep the recursion structural. -/
def go (a : List Int) (x : Int) : Nat → Nat → Nat → Nat
  | 0, lo, _ => lo
  | fuel + 1, lo, hi =>
    if lo < hi then
      if a.getD ((lo + hi) / 2) 0 < x then go a x fuel ((lo + hi) / 2 + 1) hi
      else go a x fuel lo ((lo + hi) / 2)
    else lo

def bisect (a : List Int) (x : Int) : Nat := go a x (a.length + 1) 0 a.length

/-- `segments[bisect_left(start) : bisect_left(end)]`. -/
def slice (segs : List Seg) (lo hi : Int) : List Seg :=
  let starts := segs.map (·.start)
  (segs.take (bisect starts hi)).drop (bisect starts lo)

private theorem sorted_getD {a : List Int} (h : a.Pairwise (· ≤ ·)) {i j : Nat}
    (hij : i ≤ j) (hj : j < a.length) : a.getD i 0 ≤ a.getD j 0 := by
  have hi : i < a.length := by omega
  simp only [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hi,
    List.getElem?_eq_getElem hj, Option.getD_some]
  rcases Nat.lt_or_eq_of_le hij with hlt | heq
  · exact List.pairwise_iff_getElem.1 h i j hi hj hlt
  · subst heq; exact Int.le_refl _

private theorem go_spec {a : List Int} (hs : a.Pairwise (· ≤ ·)) (x : Int) :
    ∀ fuel lo hi, hi - lo < fuel → lo ≤ hi → hi ≤ a.length →
      (∀ i, i < lo → a.getD i 0 < x) → (∀ i, hi ≤ i → i < a.length → x ≤ a.getD i 0) →
      let r := go a x fuel lo hi
      r ≤ a.length ∧ (∀ i, i < r → a.getD i 0 < x)
        ∧ (∀ i, r ≤ i → i < a.length → x ≤ a.getD i 0) := by
  intro fuel
  induction fuel with
  | zero => intro lo hi h; omega
  | succ fuel ih =>
    intro lo hi hf hle hlen low high
    simp only [go]
    split
    · split
      · rename_i hlt hmid
        refine ih _ _ (by omega) (by omega) hlen (fun i hi' => ?_) high
        have := sorted_getD hs (i := i) (j := (lo + hi) / 2) (by omega) (by omega)
        omega
      · rename_i hlt hmid
        refine ih _ _ (by omega) (by omega) (by omega) low (fun i h1 h2 => ?_)
        have := sorted_getD hs (i := (lo + hi) / 2) (j := i) h1 h2
        omega
    · have : lo = hi := by omega
      subst this
      exact ⟨hlen, low, high⟩

private theorem count_of_boundary (a : List Int) (x : Int) (r : Nat) (hr : r ≤ a.length)
    (low : ∀ i, i < r → a.getD i 0 < x)
    (high : ∀ i, r ≤ i → i < a.length → x ≤ a.getD i 0) :
    r = a.countP (fun y => decide (y < x)) := by
  induction a generalizing r with
  | nil => simp at hr; simp [hr]
  | cons y ys ih =>
    cases r with
    | zero =>
      symm
      rw [List.countP_eq_zero]
      intro z hz
      obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.1 hz
      have := high i (by omega) hi
      simp only [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hi,
        Option.getD_some] at this
      simpa using this
    | succ r =>
      have hy : y < x := by simpa using low 0 (by omega)
      have := ih r (by simpa using hr) (fun i hi => by simpa using low (i + 1) (by omega))
        (fun i h1 h2 => by simpa using high (i + 1) (by omega) (by simpa using h2))
      rw [List.countP_cons]; simp [hy, ← this]

theorem bisect_sorted {a : List Int} (hs : a.Pairwise (· ≤ ·)) (x : Int) :
    bisect a x = a.countP (fun y => decide (y < x)) := by
  have h := go_spec hs x (a.length + 1) 0 a.length (by omega) (by omega) (by omega)
    (fun i hi => by omega) (fun i h1 h2 => by omega)
  exact count_of_boundary a x _ h.1 h.2.1 h.2.2

private theorem sorted_cut (segs : List Seg)
    (hs : segs.Pairwise (fun p q => p.start ≤ q.start)) (x : Int) :
    let n := segs.countP (fun s => decide (s.start < x))
    segs.take n = segs.filter (fun s => decide (s.start < x))
      ∧ segs.drop n = segs.filter (fun s => decide (x ≤ s.start)) := by
  induction segs with
  | nil => simp
  | cons s rest ih =>
    obtain ⟨hfirst, htail⟩ := List.pairwise_cons.1 hs
    obtain ⟨h1, h2⟩ := ih htail
    by_cases h : s.start < x
    · have hn : ¬ x ≤ s.start := by omega
      simp [h, hn, h1, h2]
    · have all : ∀ t ∈ s :: rest, x ≤ t.start := by
        intro t ht
        rcases List.mem_cons.1 ht with rfl | ht
        · omega
        · have := hfirst t ht; omega
      have hzero : (s :: rest).countP (fun t => decide (t.start < x)) = 0 := by
        rw [List.countP_eq_zero]; intro t ht; have := all t ht; simp; omega
      simp only [hzero, List.take_zero, List.drop_zero]
      constructor
      · symm; rw [List.filter_eq_nil_iff]; intro t ht; have := all t ht; simp; omega
      · symm; rw [List.filter_eq_self]; intro t ht; simpa using all t ht

/-- On sorted segments the slice is exactly the segments starting inside the window. -/
theorem slice_sorted (segs : List Seg) (hs : segs.Pairwise (fun p q => p.start ≤ q.start))
    (lo hi : Int) :
    slice segs lo hi
      = (segs.filter (fun s => decide (s.start < hi))).filter
          (fun s => decide (lo ≤ s.start)) := by
  have hm : (segs.map (·.start)).Pairwise (· ≤ ·) := List.pairwise_map.2 hs
  have count : ∀ x, bisect (segs.map (·.start)) x
      = segs.countP (fun s => decide (s.start < x)) := by
    intro x; rw [bisect_sorted hm, List.countP_map]; rfl
  unfold slice
  simp only [count]
  rw [(sorted_cut segs hs hi).1]
  by_cases h : lo ≤ hi
  · have hsorted := hs.filter (fun s => decide (s.start < hi))
    have same : segs.countP (fun s => decide (s.start < lo))
        = (segs.filter (fun s => decide (s.start < hi))).countP
            (fun s => decide (s.start < lo)) := by
      rw [List.countP_filter]
      apply List.countP_congr
      intro s _; simp; omega
    rw [same, (sorted_cut _ hsorted lo).2]
  · have none : (segs.filter (fun s => decide (s.start < hi))).filter
        (fun s => decide (lo ≤ s.start)) = [] := by
      rw [List.filter_eq_nil_iff]; intro s hs'
      have := (List.mem_filter.1 hs').2; simp at this ⊢; omega
    rw [none, List.drop_eq_nil_iff, ← List.countP_eq_length_filter]
    apply List.countP_mono_left
    intro s _; simp; omega

/-- Without sorting, a segment from outside the window reaches the focus candidates. -/
theorem slice_unsorted_leaks :
    (⟨20, 5⟩ : Seg) ∈ slice [⟨10, 5⟩, ⟨100, 5⟩, ⟨20, 5⟩] 100 105 := by decide

end YtVerif.Bisect
