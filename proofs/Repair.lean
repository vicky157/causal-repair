import Std

/-!
Deterministic consequences of simultaneous coverage for binary potential harms.
Probabilities and their interval endpoints are numerators over one positive scale.
No assumption on dependence between the two potential harms is made.
-/

namespace Repair

structure Joint where
  neither : Int
  prevented : Int  -- (baseline, candidate) = (1, 0)
  induced : Int    -- (baseline, candidate) = (0, 1)
  both : Int

def Joint.baseline (j : Joint) := j.prevented + j.both
def Joint.candidate (j : Joint) := j.induced + j.both

structure Band where
  lo : Int
  hi : Int

def Band.valid (s : Int) (b : Band) := 0 ≤ b.lo ∧ b.lo ≤ b.hi ∧ b.hi ≤ s
def Band.contains (b : Band) (x : Int) := b.lo ≤ x ∧ x ≤ b.hi

/-- The coverage event for one stratum. -/
def compatible (s : Int) (b c : Band) (j : Joint) : Prop :=
  0 < s ∧ 0 ≤ j.neither ∧ 0 ≤ j.prevented ∧ 0 ≤ j.induced ∧ 0 ≤ j.both ∧
  j.neither + j.prevented + j.induced + j.both = s ∧
  b.contains j.baseline ∧ c.contains j.candidate

inductive Effect where
  | induced
  | prevented
  | change

def actual (j : Joint) : Effect → Int
  | .induced => j.induced
  | .prevented => j.prevented
  | .change => j.candidate - j.baseline

theorem net_change (j : Joint) : actual j .change = j.induced - j.prevented := by
  simp only [actual, Joint.candidate, Joint.baseline]
  omega

/-- Fréchet bounds for the two off-diagonal cells, and a direct risk difference. -/
def bounds (s : Int) (b c : Band) : Effect → Band
  | .induced => ⟨max 0 (c.lo - b.hi), min c.hi (s - b.lo)⟩
  | .prevented => ⟨max 0 (b.lo - c.hi), min b.hi (s - c.lo)⟩
  | .change => ⟨c.lo - b.hi, c.hi - b.lo⟩

theorem covered {s : Int} {b c : Band} {j : Joint} (h : compatible s b c j)
    (e : Effect) : (bounds s b c e).contains (actual j e) := by
  cases e <;> simp only [compatible, Band.contains, bounds, actual, Joint.baseline,
    Joint.candidate] at * <;> omega

private def couple (s b c overlap : Int) : Joint :=
  ⟨s - b - c + overlap, b - overlap, c - overlap, overlap⟩

private def nested (s b c : Int) := couple s b c (min b c)
private def apart (s b c : Int) := couple s b c (max 0 (b + c - s))

/-- For each effect, each endpoint is attainable given only the marginal bands.
The witnesses can differ across effects. -/
theorem sharp {s : Int} {b c : Band} (hs : 0 < s) (hb : b.valid s) (hc : c.valid s)
    (e : Effect) :
    ∃ lower upper : Joint, compatible s b c lower ∧ compatible s b c upper ∧
      actual lower e = (bounds s b c e).lo ∧ actual upper e = (bounds s b c e).hi := by
  cases e
  case' induced => refine ⟨nested s b.hi c.lo, apart s b.lo c.hi, ?_⟩
  case' prevented => refine ⟨nested s b.lo c.hi, apart s b.hi c.lo, ?_⟩
  case' change => refine ⟨nested s b.hi c.lo, nested s b.lo c.hi, ?_⟩
  all_goals
    simp only [compatible, Band.valid, Band.contains, Joint.baseline, Joint.candidate,
      actual, bounds, nested, apart, couple] at *
    omega

structure Stratum where
  weight : Nat
  baseline : Band
  candidate : Band
  truth : Joint
  switch : Bool

/-- Each row carries its own switch. A row left on baseline has exactly zero effect. -/
def total (rows : List Stratum) (f : Stratum → Int) : Int :=
  (rows.map fun r => if r.switch then (r.weight : Int) * f r else 0).sum

private theorem total_mono {rows : List Stratum} {f g : Stratum → Int}
    (h : ∀ r ∈ rows, f r ≤ g r) : total rows f ≤ total rows g := by
  induction rows with
  | nil => exact Int.le_refl 0
  | cons r rest ih =>
    obtain ⟨head, tail⟩ := List.forall_mem_cons.mp h
    simp only [total, List.map_cons, List.sum_cons]
    apply Int.add_le_add _ (ih tail)
    split
    · exact Int.mul_le_mul_of_nonneg_left head (Int.ofNat_nonneg _)
    · exact Int.le_refl 0

/-- Simultaneous coverage implies coverage under *any* pattern of switches
and any nonnegative weights. Both sides use the same implicit denominator. -/
theorem selected {s : Int} (rows : List Stratum)
    (h : ∀ r ∈ rows, compatible s r.baseline r.candidate r.truth) (e : Effect) :
    total rows (fun r => (bounds s r.baseline r.candidate e).lo) ≤
      total rows (fun r => actual r.truth e) ∧
    total rows (fun r => actual r.truth e) ≤
      total rows (fun r => (bounds s r.baseline r.candidate e).hi) :=
  ⟨total_mono (fun r hr => (covered (h r hr) e).1),
   total_mono (fun r hr => (covered (h r hr) e).2)⟩

def baselineRisk (rows : List Stratum) : Int :=
  (rows.map fun r => (r.weight : Int) * r.truth.baseline).sum

def policyRisk (rows : List Stratum) : Int :=
  (rows.map fun r => (r.weight : Int) *
    (if r.switch then r.truth.candidate else r.truth.baseline)).sum

theorem change_identity (rows : List Stratum) :
    policyRisk rows - baselineRisk rows = total rows (fun r => actual r.truth .change) := by
  induction rows with
  | nil => rfl
  | cons r rest ih =>
    simp only [policyRisk, baselineRisk, total, List.map_cons, List.sum_cons, actual,
      Int.mul_sub] at *
    have move (a b c d : Int) : (a + b) - (c + d) = (a - c) + (b - d) := by omega
    rw [move, ih]
    split <;> simp

/-- A gate that switches only on separation of the marginal bands cannot
increase average harm under any mixture of the covered strata. -/
theorem safe_switch {s : Int} (rows : List Stratum)
    (h : ∀ r ∈ rows, compatible s r.baseline r.candidate r.truth)
    (gate : ∀ r ∈ rows, r.switch = true → r.candidate.hi ≤ r.baseline.lo) :
    policyRisk rows ≤ baselineRisk rows := by
  induction rows with
  | nil => exact Int.le_refl 0
  | cons r rest ih =>
    obtain ⟨head, tail⟩ := List.forall_mem_cons.mp h
    obtain ⟨cert, gates⟩ := List.forall_mem_cons.mp gate
    simp only [policyRisk, baselineRisk, List.map_cons, List.sum_cons]
    apply Int.add_le_add _ (ih tail gates)
    apply Int.mul_le_mul_of_nonneg_left _ (Int.ofNat_nonneg _)
    split
    · next switched =>
        have delta := (covered head .change).2
        simp only [actual, bounds] at delta
        have := cert switched
        omega
    · exact Int.le_refl _

end Repair
