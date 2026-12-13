import YtVerif.Windows
import YtVerif.Moments
import YtVerif.Selection

/-! Design layer 2: filter → input contract → windows → selection → results.
Ranking is an arbitrary function that only ever sees ids and segments, mirroring
"search never interprets `metadata` or `url_template`" (both are `extra` here). -/
namespace YtVerif.Search

open Windows (Seg)
open Moments (Cand)

structure Video (μ : Type) where
  id : Nat
  segs : List Seg
  extra : μ

/-- One id means one record; exact repeats are harmless. -/
def Consistent {μ} (vs : List (Video μ)) : Prop := ∀ a ∈ vs, ∀ b ∈ vs, a.id = b.id → a = b

/-- What search needs from whoever builds its input (`documents.validate_videos`). -/
structure Valid {μ} (vs : List (Video μ)) : Prop where
  ids : Consistent vs
  sorted : ∀ v ∈ vs, v.segs.Pairwise (fun p q => p.start ≤ q.start)
  nonneg : ∀ v ∈ vs, ∀ s ∈ v.segs, 0 ≤ s.start

def view {μ} (vs : List (Video μ)) : List (Nat × List Seg) := vs.map fun v => (v.id, v.segs)

def stopOf : List Seg → Int
  | [] => 0
  | x :: xs => xs.foldl (fun m s => max m (s.start + s.dur)) (x.start + x.dur)

def windowsOf (w s : Int) (p : Nat × List Seg) : List Cand :=
  (Windows.windows w s (-s) p.2).map fun o => ⟨p.1, o.1, stopOf o.2⟩

def candidates (w s : Int) (vw : List (Nat × List Seg)) : List Cand :=
  vw.flatMap (windowsOf w s)

abbrev Ranker := List (Nat × List Seg) → List Cand → List Cand

/-- A ranker may reorder and drop candidates, never invent them. -/
def Sound (rank : Ranker) : Prop := ∀ vw cs, ∀ c ∈ rank vw cs, c ∈ cs

structure Result (μ : Type) where
  video : Nat
  extra : μ
  moments : List Cand

def groups {μ} (w s : Int) (L M : Nat) (rank : Ranker) (vs : List (Video μ)) :
    Moments.Groups :=
  Moments.loop L M [] (rank (view vs) (candidates w s (view vs)))

def attach {μ} (vs : List (Video μ)) (e : Nat × List Cand) : Option (Result μ) :=
  (vs.find? (fun v => v.id == e.1)).map fun v => ⟨e.1, v.extra, e.2⟩

def search {μ} (w s : Int) (L M : Nat) (rank : Ranker) (vs : List (Video μ)) :
    List (Result μ) :=
  (groups w s L M rank vs).filterMap (attach vs)

/-! ## Search knows nothing about the source -/

def relabel {μ ν} (f : μ → ν) (v : Video μ) : Video ν := ⟨v.id, v.segs, f v.extra⟩

/-- Changing metadata/links changes only what is copied out: not which videos or
moments are returned, nor their order. -/
theorem independent_of_extra {μ ν} (f : μ → ν) (w s : Int) (L M : Nat) (rank : Ranker)
    (vs : List (Video μ)) :
    search w s L M rank (vs.map (relabel f))
      = (search w s L M rank vs).map (fun r => ⟨r.video, f r.extra, r.moments⟩) := by
  have hv : view (vs.map (relabel f)) = view vs := by
    simp [view, relabel, Function.comp_def]
  have ha : ∀ e, attach (vs.map (relabel f)) e
      = (attach vs e).map (fun r => ⟨r.video, f r.extra, r.moments⟩) := by
    intro e
    simp [attach, List.find?_map, Function.comp_def, relabel]
  unfold search groups
  rw [hv, List.map_filterMap]
  congr 1
  funext e
  exact ha e

/-! ## Results are complete and correctly attributed -/

private theorem windowsOf_video {w s p c} (h : c ∈ windowsOf w s p) : c.video = p.1 := by
  obtain ⟨o, _, rfl⟩ := List.mem_map.1 h
  rfl

private theorem origin {μ} {w s : Int} {L M : Nat} (hM : 1 ≤ M) {rank : Ranker}
    (hr : Sound rank) (vs : List (Video μ)) :
    ∀ e ∈ groups w s L M rank vs,
      e.2 ≠ [] ∧ ∀ c ∈ e.2, ∃ v ∈ vs, v.id = e.1 ∧ c ∈ windowsOf w s (v.id, v.segs) := by
  intro e he
  have inv := Moments.select_correct L hM (rank (view vs) (candidates w s (view vs)))
  have good := inv.good e he
  refine ⟨good.nonempty, fun c hc => ?_⟩
  obtain ⟨hvid, hmem⟩ := good.owned c hc
  obtain ⟨p, hp, hcp⟩ := List.mem_flatMap.1 (hr _ _ c hmem)
  obtain ⟨v, hv, rfl⟩ := List.mem_map.1 hp
  exact ⟨v, hv, (windowsOf_video hcp).symm.trans hvid, hcp⟩

/-- With consistent ids, a result carries the metadata of exactly the video whose windows
produced all of its moments. -/
theorem attribution {μ} {w s : Int} {L M : Nat} (hM : 1 ≤ M) {rank : Ranker}
    (hr : Sound rank) {vs : List (Video μ)} (ids : Consistent vs) :
    ∀ r ∈ search w s L M rank vs, ∃ v ∈ vs, v.id = r.video ∧ v.extra = r.extra
      ∧ ∀ m ∈ r.moments, m ∈ windowsOf w s (v.id, v.segs) := by
  intro r hrm
  obtain ⟨e, he, ha⟩ := List.mem_filterMap.1 hrm
  obtain ⟨v, hf, rfl⟩ := Option.map_eq_some_iff.1 ha
  have hv := List.mem_of_find?_eq_some hf
  have hid : v.id = e.1 := by simpa using List.find?_some hf
  refine ⟨v, hv, hid, rfl, fun m hm => ?_⟩
  obtain ⟨v', hv', hid', hw⟩ := (origin hM hr vs e he).2 m hm
  rw [ids v hv v' hv' (hid.trans hid'.symm)]
  exact hw

/-- Every selected group becomes a result: the metadata lookup cannot fail. -/
theorem no_group_lost {μ} {w s : Int} {L M : Nat} (hM : 1 ≤ M) {rank : Ranker}
    (hr : Sound rank) (vs : List (Video μ)) :
    (search w s L M rank vs).map (·.video) = (groups w s L M rank vs).map (·.1) := by
  have found : ∀ e ∈ groups w s L M rank vs, ∃ v, vs.find? (fun v => v.id == e.1) = some v := by
    intro e he
    obtain ⟨hne, hc⟩ := origin hM hr vs e he
    obtain ⟨c, hcm⟩ := List.exists_mem_of_ne_nil _ hne
    obtain ⟨v, hv, hid, _⟩ := hc c hcm
    exact Option.isSome_iff_exists.1 (List.find?_isSome.2 ⟨v, hv, by simpa using hid⟩)
  unfold search
  generalize groups w s L M rank vs = g at found
  induction g with
  | nil => rfl
  | cons e es ih =>
    obtain ⟨v, hv⟩ := found e (by simp)
    have : attach vs e = some ⟨e.1, v.extra, e.2⟩ := by simp [attach, hv]
    rw [List.filterMap_cons_some this, List.map_cons, List.map_cons,
      ih (fun x hx => found x (by simp [hx]))]

/-- One result per video, at most `L` of them. -/
theorem results_distinct {μ} {w s : Int} {L M : Nat} (hM : 1 ≤ M) {rank : Ranker}
    (hr : Sound rank) (vs : List (Video μ)) :
    ((search w s L M rank vs).map (·.video)).Nodup
      ∧ (search w s L M rank vs).length ≤ L := by
  have inv := Moments.select_correct L hM (rank (view vs) (candidates w s (view vs)))
  have h := no_group_lost (w := w) (s := s) (L := L) hM hr vs
  refine ⟨h ▸ inv.distinct, ?_⟩
  have := congrArg List.length h
  simp only [List.length_map] at this
  rw [this]; exact inv.videos

/-- Under the contract every segment is searchable. -/
theorem every_segment_searchable {μ} {w s : Int} (hs : 0 < s) (hsw : s ≤ w)
    {vs : List (Video μ)} (valid : Valid vs) :
    ∀ v ∈ vs, ∀ seg ∈ v.segs, ∃ o ∈ Windows.windows w s (-s) v.segs,
      seg ∈ o.2 ∧ (⟨v.id, o.1, stopOf o.2⟩ : Cand) ∈ candidates w s (view vs) := by
  intro v hv seg hseg
  obtain ⟨o, ho, hin⟩ :=
    Windows.every_segment_covered hs hsw v.segs (valid.nonneg v hv) seg hseg
  refine ⟨o, ho, hin, List.mem_flatMap.2 ⟨(v.id, v.segs), ?_, ?_⟩⟩
  · exact List.mem_map.2 ⟨v, hv, rfl⟩
  · exact List.mem_map.2 ⟨o, ho, rfl⟩

/-! ## The filter satisfies the contract -/

def ofVersions {μ} (info : Selection.Version → μ) (vs : List Selection.Version) :
    List (Video μ) :=
  (Selection.select vs).map fun v => ⟨v.video, v.segs, info v⟩

/-- Given what SQLite guarantees per stored version (`ORDER BY start`, `start >= 0`),
the filter's output meets every requirement of search. -/
theorem filter_meets_contract {μ} (info : Selection.Version → μ)
    (vs : List Selection.Version)
    (sorted : ∀ v ∈ vs, v.segs.Pairwise (fun p q => p.start ≤ q.start))
    (nonneg : ∀ v ∈ vs, ∀ s ∈ v.segs, 0 ≤ s.start) : Valid (ofVersions info vs) := by
  have sound := Selection.go_sound [] vs
  refine ⟨?_, ?_, ?_⟩
  · have nodup : ((ofVersions info vs).map (·.id)).Nodup := by
      simpa [ofVersions, Selection.select, Function.comp_def] using Selection.go_nodup [] vs
    generalize ofVersions info vs = l at nodup
    intro a ha b hb hid
    induction l with
    | nil => simp at ha
    | cons x xs ih =>
      rw [List.map_cons, List.nodup_cons] at nodup
      have head : ∀ y ∈ xs, y.id ≠ x.id := fun y hy he => nodup.1 (List.mem_map.2 ⟨y, hy, he⟩)
      cases List.mem_cons.1 ha with
      | inl hax =>
        cases List.mem_cons.1 hb with
        | inl hbx => rw [hax, hbx]
        | inr hbs => exact absurd (hid.symm.trans (congrArg Video.id hax)) (head b hbs)
      | inr has =>
        cases List.mem_cons.1 hb with
        | inl hbx => exact absurd (hid.trans (congrArg Video.id hbx)) (head a has)
        | inr hbs => exact ih nodup.2 has hbs
  · intro v hv
    obtain ⟨o, ho, rfl⟩ := List.mem_map.1 hv
    exact sorted o (sound o ho).1
  · intro v hv
    obtain ⟨o, ho, rfl⟩ := List.mem_map.1 hv
    exact nonneg o (sound o ho).1

/-! ## The runtime check is exactly the contract -/

def accepts {μ} [DecidableEq μ] (vs : List (Video μ)) : Bool :=
  (vs.all fun a => vs.all fun b =>
      decide (a.id = b.id → a.segs = b.segs ∧ a.extra = b.extra))
    && vs.all fun v =>
      decide (v.segs.Pairwise (fun p q => p.start ≤ q.start))
        && v.segs.all (fun s => decide (0 ≤ s.start))

theorem accepts_iff {μ} [DecidableEq μ] (vs : List (Video μ)) :
    accepts vs = true ↔ Valid vs := by
  simp only [accepts, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq]
  constructor
  · rintro ⟨ids, rest⟩
    refine ⟨fun a ha b hb h => ?_, fun v hv => (rest v hv).1, fun v hv => (rest v hv).2⟩
    obtain ⟨h1, h2⟩ := ids a ha b hb h
    cases a; cases b; simp_all
  · rintro ⟨ids, sorted, nonneg⟩
    refine ⟨fun a ha b hb h => ?_, fun v hv => ⟨sorted v hv, nonneg v hv⟩⟩
    rw [ids a ha b hb h]; exact ⟨rfl, rfl⟩

/-! ## Why the contract is needed: counterexamples (the check rejects them) -/

private def twice : List (Video String) := [⟨1, [⟨0, 5⟩], "A"⟩, ⟨1, [⟨500, 5⟩], "B"⟩]

/-- Conflicting ids: video B's moment is reported under video A's metadata. -/
theorem duplicate_ids_mix_videos :
    (search 60 30 5 3 (fun _ c => c) twice).map (fun r => (r.extra, r.moments.map (·.start)))
      = [("A", [0, 500])] := by decide

/-- A negative start is silently unsearchable. -/
theorem negative_start_is_dropped :
    windowsOf 60 30 (1, [⟨-5, 3⟩]) = [] := by decide

end YtVerif.Search
