/-! Model of `split_audio` (`transcript_collector/engines/whisper.py`).
Samples are list elements; the VAD is an arbitrary function returning the chosen pause. -/
namespace YtVerif.SplitAudio

/-- Cut position relative to the chunk start: middle of the pause, else the limit. -/
def cutPoint (limit search : Nat) (g : Nat × Nat) : Nat :=
  if g.1 < g.2 then limit - search + (g.1 + g.2) / 2 else limit

theorem cutPoint_ge (limit search : Nat) (g : Nat × Nat) :
    limit - search ≤ cutPoint limit search g := by
  unfold cutPoint; split <;> omega

theorem cutPoint_le {limit search : Nat} {g : Nat × Nat}
    (h : search < limit) (hg : g.2 ≤ search) : cutPoint limit search g ≤ limit := by
  unfold cutPoint; split <;> omega

def split {α} (limit search : Nat) (gap : List α → Nat × Nat) (h : search < limit)
    (audio : List α) : List (List α) :=
  if audio.length ≤ limit then [audio]
  else
    let cut := cutPoint limit search (gap ((audio.take limit).drop (limit - search)))
    audio.take cut :: split limit search gap h (audio.drop cut)
termination_by audio.length
decreasing_by
  have := cutPoint_ge limit search (gap ((audio.take limit).drop (limit - search)))
  simp only [List.length_drop]; omega

variable {α : Type} {limit search : Nat} {gap : List α → Nat × Nat} (h : search < limit)

/-- No sample is lost, duplicated or reordered (for any VAD behaviour). -/
theorem split_flatten (audio : List α) : (split limit search gap h audio).flatten = audio := by
  induction audio using split.induct limit search gap h with
  | case1 audio hl => rw [split]; simp [hl]
  | case2 audio hl cut ih =>
    rw [split]; simp only [if_neg hl, List.flatten_cons]
    rw [ih, List.take_append_drop]

/-- Every chunk respects the limit, provided the VAD stays inside the search window. -/
theorem split_length_le (hg : ∀ w, (gap w).2 ≤ search) (audio : List α) :
    ∀ c ∈ split limit search gap h audio, c.length ≤ limit := by
  induction audio using split.induct limit search gap h with
  | case1 audio hl => rw [split]; simp [hl]
  | case2 audio hl cut ih =>
    rw [split]; simp only [if_neg hl, List.mem_cons]
    rintro c (rfl | hc)
    · have := cutPoint_le h (hg ((audio.take limit).drop (limit - search)))
      simp only [List.length_take]; omega
    · exact ih c hc

theorem split_ne_nil (audio : List α) : split limit search gap h audio ≠ [] := by
  rw [split]; split <;> simp

/-- Every chunk except the last is at least `limit - search` long (hence nonempty). -/
theorem split_dropLast_length (audio : List α) :
    ∀ c ∈ (split limit search gap h audio).dropLast, limit - search ≤ c.length := by
  induction audio using split.induct limit search gap h with
  | case1 audio hl => rw [split]; simp [hl]
  | case2 audio hl cut ih =>
    rw [split]; simp only [if_neg hl]
    rw [List.dropLast_cons_of_ne_nil (split_ne_nil h _)]
    simp only [List.mem_cons]
    rintro c (rfl | hc)
    · have := cutPoint_ge limit search (gap ((audio.take limit).drop (limit - search)))
      simp only [List.length_take]; omega
    · exact ih c hc

/-! The pause choice made by the Python code, used by the oracle. -/

/-- `zip(edges[::2], edges[1::2])`: pauses between speech spans inside the search window. -/
def gaps (search : Nat) : Nat → List (Nat × Nat) → List (Nat × Nat)
  | prev, [] => [(prev, search)]
  | prev, (s, e) :: rest => (prev, s) :: gaps search e rest

/-- Python's `max(..., key=length)`: the first longest pause. -/
def pickGap (search : Nat) (speech : List (Nat × Nat)) : Nat × Nat :=
  match gaps search 0 speech with
  | [] => (0, search)
  | g :: gs => gs.foldl (fun best x => if x.2 - x.1 > best.2 - best.1 then x else best) g

theorem gaps_right_le (search : Nat) (speech : List (Nat × Nat))
    (hs : ∀ p ∈ speech, p.1 ≤ search) (prev : Nat) :
    ∀ g ∈ gaps search prev speech, g.2 ≤ search := by
  induction speech generalizing prev with
  | nil => simp [gaps]
  | cons p rest ih =>
    simp only [gaps, List.mem_cons]
    rintro g (rfl | hg)
    · exact hs p (by simp)
    · exact ih (fun q hq => hs q (by simp [hq])) _ g hg

/-- The real VAD contract (speech starts inside the window) gives the hypothesis above. -/
theorem pickGap_right_le (search : Nat) (speech : List (Nat × Nat))
    (hs : ∀ p ∈ speech, p.1 ≤ search) : (pickGap search speech).2 ≤ search := by
  have hall := gaps_right_le search speech hs 0
  unfold pickGap
  split
  · simp
  · rename_i g gs heq
    rw [heq] at hall
    have key : ∀ (l : List (Nat × Nat)) (b : Nat × Nat), b.2 ≤ search →
        (∀ x ∈ l, x.2 ≤ search) →
        (l.foldl (fun best x => if x.2 - x.1 > best.2 - best.1 then x else best) b).2
          ≤ search := by
      intro l
      induction l with
      | nil => simp
      | cons x xs ih =>
        intro b hb hl
        simp only [List.foldl_cons]
        apply ih
        · split
          · exact hl x (by simp)
          · exact hb
        · exact fun y hy => hl y (by simp [hy])
    exact key gs g (hall g (by simp)) (fun x hx => hall x (by simp [hx]))

end YtVerif.SplitAudio
