/-! Model of the greedy moment selection in `SearchEngine._search` (`video_search/search.py`).
The input list is the ranked candidate order; scores themselves are not modelled. -/
namespace YtVerif.Moments

structure Cand where
  video : Nat
  start : Int
  stop : Int
  deriving DecidableEq, Repr

/-- Same test as Python; windows touching at an endpoint do not overlap. -/
def overlaps (a b : Cand) : Bool := decide (max a.start b.start < min a.stop b.stop)

/-- Insertion-ordered dict: video ↦ selected moments. -/
abbrev Groups := List (Nat × List Cand)

def has (g : Groups) (v : Nat) : Bool := g.any (fun e => e.1 == v)

def extend (M : Nat) (c : Cand) (e : Nat × List Cand) : Nat × List Cand :=
  if e.1 = c.video ∧ e.2.length < M ∧ e.2.any (overlaps c) = false then (e.1, e.2 ++ [c]) else e

def step (L M : Nat) (g : Groups) (c : Cand) : Groups :=
  if has g c.video then g.map (extend M c)
  else if g.length < L then g ++ [(c.video, [c])] else g

def full (L M : Nat) (g : Groups) : Bool := g.length == L && g.all (fun e => M ≤ e.2.length)

/-- The Python loop, including its early `break`. -/
def loop (L M : Nat) : Groups → List Cand → Groups
  | g, [] => g
  | g, c :: cs => if full L M (step L M g c) then step L M g c else loop L M (step L M g c) cs

/-! ## The early `break` never changes the result -/

theorem step_of_full {L M : Nat} {g : Groups} (h : full L M g = true) (c : Cand) :
    step L M g c = g := by
  simp only [full, Bool.and_eq_true, beq_iff_eq, List.all_eq_true, decide_eq_true_eq] at h
  unfold step
  split
  · have : g.map (extend M c) = g.map id := by
      apply List.map_congr_left
      intro e he
      have := h.2 e he
      unfold extend; rw [if_neg (by omega)]; rfl
    simpa using this
  · rw [if_neg (by omega)]

theorem loop_eq_foldl (L M : Nat) (g : Groups) (cs : List Cand) :
    loop L M g cs = cs.foldl (step L M) g := by
  induction cs generalizing g with
  | nil => rfl
  | cons c cs ih =>
    rw [loop, List.foldl_cons]; split
    · rename_i h
      have : ∀ l : List Cand, l.foldl (step L M) (step L M g c) = step L M g c := by
        intro l
        induction l with
        | nil => rfl
        | cons d ds ihd => rw [List.foldl_cons, step_of_full h, ihd]
      rw [this]
    · exact ih _

/-! ## Invariant -/

/-- Why a candidate is absent from the output (or present). -/
def Justified (L M : Nat) (g : Groups) (c : Cand) : Prop :=
  (∃ e ∈ g, e.1 = c.video ∧ (c ∈ e.2 ∨ M ≤ e.2.length ∨ e.2.any (overlaps c) = true))
    ∨ (has g c.video = false ∧ L ≤ g.length)

structure Good (M : Nat) (seen : List Cand) (e : Nat × List Cand) : Prop where
  quota : e.2.length ≤ M
  disjoint : e.2.Pairwise (fun a b => overlaps a b = false)
  owned : ∀ c ∈ e.2, c.video = e.1 ∧ c ∈ seen
  /-- The first moment is the best-ranked candidate of that video. -/
  best : e.2.head? = seen.find? (fun c => c.video == e.1)
  nonempty : e.2 ≠ []

structure Inv (L M : Nat) (seen : List Cand) (g : Groups) : Prop where
  videos : g.length ≤ L
  distinct : (g.map Prod.fst).Nodup
  good : ∀ e ∈ g, Good M seen e
  justified : ∀ c ∈ seen, Justified L M g c

theorem has_iff (g : Groups) (v : Nat) : has g v = true ↔ ∃ e ∈ g, e.1 = v := by
  simp [has]

private theorem overlaps_comm (a b : Cand) : overlaps a b = overlaps b a := by
  unfold overlaps; rw [Int.max_comm, Int.min_comm]

theorem extend_fst (M : Nat) (c : Cand) (e) : (extend M c e).1 = e.1 := by
  unfold extend; split <;> rfl

private theorem good_extend {M seen e} (c : Cand) (h : Good M seen e) :
    Good M (seen ++ [c]) (extend M c e) := by
  have found : (seen ++ [c]).find? (fun d => d.video == e.1)
      = seen.find? (fun d => d.video == e.1) := by
    have : e.2.head?.isSome := by
      cases h2 : e.2 with
      | nil => exact absurd h2 h.nonempty
      | cons => rfl
    rw [h.best] at this
    rw [List.find?_append]
    obtain ⟨d, hd⟩ := Option.isSome_iff_exists.1 this
    simp [hd]
  unfold extend
  split
  · rename_i hc
    obtain ⟨hv, hlen, hov⟩ := hc
    refine ⟨by simp; omega, ?_, ?_, ?_, by simp⟩
    · refine List.pairwise_append.2 ⟨h.disjoint, by simp, ?_⟩
      intro a ha b hb
      rw [List.mem_singleton.1 hb, overlaps_comm]
      exact Bool.eq_false_iff.2 (List.any_eq_false.1 hov a ha)
    · intro d hd
      rcases List.mem_append.1 hd with hd | hd
      · exact ⟨(h.owned d hd).1, by simp [(h.owned d hd).2]⟩
      · simp at hd; subst hd; exact ⟨hv.symm, by simp⟩
    · show (e.2 ++ [c]).head? = (seen ++ [c]).find? (fun d => d.video == e.1)
      rw [found, ← h.best, List.head?_append]
      cases h2 : e.2 with
      | nil => exact absurd h2 h.nonempty
      | cons => simp
  · exact ⟨h.quota, h.disjoint,
      fun d hd => ⟨(h.owned d hd).1, by simp [(h.owned d hd).2]⟩,
      by rw [found]; exact h.best, h.nonempty⟩

private theorem extend_mono (M : Nat) (c d : Cand) (e : Nat × List Cand)
    (h : d ∈ e.2 ∨ M ≤ e.2.length ∨ e.2.any (overlaps d) = true) :
    d ∈ (extend M c e).2 ∨ M ≤ (extend M c e).2.length
      ∨ (extend M c e).2.any (overlaps d) = true := by
  unfold extend; split
  · rcases h with h | h | h
    · exact .inl (by simp [h])
    · exact .inr (.inl (by simp; omega))
    · exact .inr (.inr (by rw [List.any_append, h]; rfl))
  · exact h

theorem inv_step {L M : Nat} (hM : 1 ≤ M) {seen g} (c : Cand) (h : Inv L M seen g) :
    Inv L M (seen ++ [c]) (step L M g c) := by
  unfold step
  split
  · rename_i hhas
    have hfst : (g.map (extend M c)).map Prod.fst = g.map Prod.fst := by
      rw [List.map_map]; apply List.map_congr_left; intro e _; exact extend_fst M c e
    have old : ∀ d, Justified L M g d → Justified L M (g.map (extend M c)) d := by
      rintro d (⟨e, he, hv, hj⟩ | ⟨hn, hl⟩)
      · exact .inl ⟨extend M c e, List.mem_map_of_mem he, by rw [extend_fst]; exact hv,
          extend_mono M c d e hj⟩
      · refine .inr ⟨?_, by simpa using hl⟩
        have : has (g.map (extend M c)) d.video = has g d.video := by
          simp [has, List.any_map, Function.comp_def, extend_fst]
        rw [this]; exact hn
    refine ⟨by simpa using h.videos, hfst ▸ h.distinct, ?_, ?_⟩
    · intro e he
      obtain ⟨e0, he0, rfl⟩ := List.mem_map.1 he
      exact good_extend c (h.good e0 he0)
    · intro d hd
      rcases List.mem_append.1 hd with hd | hd
      · exact old d (h.justified d hd)
      · rw [List.mem_singleton.1 hd]
        obtain ⟨e, he, hv⟩ := (has_iff _ _).1 hhas
        refine .inl ⟨extend M c e, List.mem_map_of_mem he, by rw [extend_fst]; exact hv, ?_⟩
        unfold extend; split
        · exact .inl (by simp)
        · rename_i hc
          refine .inr ?_
          by_cases hlen : e.2.length < M
          · refine .inr ?_
            cases hany : e.2.any (overlaps c)
            · exact absurd ⟨hv, hlen, hany⟩ hc
            · rfl
          · exact .inl (by omega)
  · rename_i hnew
    have hnew : has g c.video = false := by simpa using hnew
    have absent : ∀ e ∈ g, e.1 ≠ c.video := by
      intro e he hv
      rw [(has_iff g c.video).2 ⟨e, he, hv⟩] at hnew
      exact Bool.noConfusion hnew
    have keepGood : ∀ e ∈ g, Good M (seen ++ [c]) e := by
      intro e he
      have := good_extend c (h.good e he)
      rwa [show extend M c e = e by
        unfold extend; rw [if_neg]; exact fun hc => absent e he hc.1] at this
    split
    · rename_i hroom
      -- no earlier candidate of this video exists, otherwise it would have been added
      have fresh : ∀ d ∈ seen, d.video ≠ c.video := by
        intro d hd hv
        rcases h.justified d hd with ⟨e, he, hev, _⟩ | ⟨_, hl⟩
        · exact absent e he (hev.trans hv)
        · omega
      refine ⟨by simp; omega, ?_, ?_, ?_⟩
      · rw [List.map_append, List.nodup_append]
        refine ⟨h.distinct, by simp, ?_⟩
        intro a ha b hb
        obtain ⟨e, he, rfl⟩ := List.mem_map.1 ha
        simp at hb; subst hb
        exact absent e he
      · intro e he
        rcases List.mem_append.1 he with he | he
        · exact keepGood e he
        · rw [List.mem_singleton.1 he]
          refine ⟨by simpa using hM, by simp, by simp, ?_, by simp⟩
          have : seen.find? (fun d => d.video == c.video) = none := by
            rw [List.find?_eq_none]; intro d hd; simpa using fresh d hd
          simp [List.find?_append, this]
      · intro d hd
        rcases List.mem_append.1 hd with hd | hd
        · rcases h.justified d hd with ⟨e, he, hv, hj⟩ | ⟨_, hl⟩
          · exact .inl ⟨e, by simp [he], hv, hj⟩
          · omega
        · rw [List.mem_singleton.1 hd]
          exact .inl ⟨(c.video, [c]), by simp, rfl, .inl (by simp)⟩
    · rename_i hfull
      refine ⟨h.videos, h.distinct, keepGood, ?_⟩
      intro d hd
      rcases List.mem_append.1 hd with hd | hd
      · exact h.justified d hd
      · rw [List.mem_singleton.1 hd]
        exact .inr ⟨hnew, by omega⟩

/-- Main theorem: the loop's output satisfies every invariant over all candidates. -/
theorem select_correct (L : Nat) {M : Nat} (hM : 1 ≤ M) (cs : List Cand) :
    Inv L M cs (loop L M [] cs) := by
  have aux : ∀ (rest seen : List Cand) (g : Groups), Inv L M seen g →
      Inv L M (seen ++ rest) (rest.foldl (step L M) g) := by
    intro rest
    induction rest with
    | nil => intro seen g h; simpa using h
    | cons c cs ih =>
      intro seen g h
      simpa using ih (seen ++ [c]) _ (inv_step hM c h)
  rw [loop_eq_foldl]
  simpa using aux cs [] [] ⟨by simp, by simp, by simp, by simp⟩

end YtVerif.Moments
