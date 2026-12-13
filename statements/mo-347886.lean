import Mathlib

/-!
# How often can we renormalize unimodal maps?

Source: https://mathoverflow.net/questions/347886 (Severin Schraven)
Credit: @jaykobdetar

We give an exact test for every depth, including for discontinuous maps.
The input beyond the iteration counts is a finite word over a countable set.
For continuous maps take limits = false. For fixed markers and separators,
failure then has a finite witness (with exact comparisons of sample and
iterate values). For arbitrary maps the additional rule takes limits at
sample points. Its premise amounts to finding an already generated point
within 1/m for each positive integer m.
Thus the first failing depth minus one is the maximum, and passing at every
depth means there is no finite bound. We also address the distinction between
a formula and a terminating numerical decision. Even the first decision is
discontinuous in the logistic parameter, with unbounded depths arbitrarily
close to a parameter of depth zero. Thus finite precision queries alone
cannot decide the answer for every parameter. Any finite transcript at 4
with positive slack remains valid at some such nearby parameter.

We use the definition in the post, including its edit. The intervals are
nondegenerate and compact since they are homeomorphic to the unit interval.
Keep them in the original coordinates. An interval homeomorphism preserves
order or reverses it, so the two possible orientations of a conjugate give
a peak or a trough. Conversely one can use an affine homeomorphism in the
appropriate direction. Conjugacies transport subintervals and commute with
iteration. No disjointness of intermediate images is required. As in the
question, the value at the turning point is left out of both strict tests.
-/

namespace OMA.S_mo_347886

open Set Filter Topology Function
noncomputable section

def Turns (g : ℝ → ℝ) (J : Set ℝ) (c : ℝ) : Prop :=
  (StrictMonoOn g (J ∩ Iio c) ∧ StrictAntiOn g (J ∩ Ioi c)) ∨
  (StrictAntiOn g (J ∩ Iio c) ∧ StrictMonoOn g (J ∩ Ioi c))

def Unimodal (f : ℝ → ℝ) : Prop :=
  MapsTo f (Icc 0 1) (Icc 0 1) ∧
    ∃ c ∈ Ioo (0 : ℝ) 1, StrictMonoOn f (Ico 0 c) ∧ StrictAntiOn f (Ioc c 1)

/-- Can we carry out k successive renormalizations? -/
def Depth : ℕ → (ℝ → ℝ) → ℝ → ℝ → Prop
  | 0, _, _, _ => True
  | k+1, f, l, r => ∃ (n : ℕ) (a c b : ℝ),
      l ≤ a ∧ a < c ∧ c < b ∧ b ≤ r ∧ (l < a ∨ b < r) ∧
      MapsTo (f^[n+2]) (Icc a b) (Icc a b) ∧ Turns (f^[n+2]) (Icc a b) c ∧
      Depth k (f^[n+2]) a b

/-- Away from this countable sample we have a germ of one strict orientation.
The sample can be made by taking rationals, endpoints, turn and jumps, then
adding all their preimages on the unit interval at all finite times. -/
def Regular (g : ℝ → ℝ) (x : ℝ) : Prop :=
  ContinuousAt g x ∧ ∃ U ∈ 𝓝 x, StrictMonoOn g U ∨ StrictAntiOn g U

def Net (f : ℝ → ℝ) (D : Set ℝ) : Prop :=
  D.Countable ∧ Dense D ∧ ∀ x ∈ Icc (0 : ℝ) 1, x ∉ D → Regular f x ∧ f x ∉ D

/-- Rules on sample points. The last rule can be switched off for continuous maps.
In that case every membership has a finite derivation. -/
inductive Grow (D : Set ℝ) (limits : Bool) (g : ℝ → ℝ) (S : Set ℝ) : ℝ → Prop
  | seed {x} : x ∈ S → Grow D limits g S x
  | fill {x y z} : Grow D limits g S x → Grow D limits g S z →
      y ∈ D → x < y → y < z → Grow D limits g S y
  | move {x y} : Grow D limits g S x → y ∈ D →
      y ∈ uIcc x (g x) → Grow D limits g S y
  | lim {x} (y : ℕ → ℝ) : limits = true → x ∈ D →
      (∀ n, Grow D limits g S (y n)) → Tendsto y atTop (𝓝 x) → Grow D limits g S x

/-- A letter specifies an iteration count minus two and three sample markers. -/
abbrev Letter (D : Set ℝ) := ℕ × D × D × D

/-- Work from the inside out. No interval endpoints are supplied. -/
def sample {D : Set ℝ} (limits : Bool) : (ℝ → ℝ) → List (Letter D) → Set ℝ
  | _, [] => ∅
  | f, (n,u,_,v) :: w =>
      {x | Grow D limits (f^[n+2]) (insert (u : ℝ) (insert (v : ℝ) (sample limits (f^[n+2]) w))) x}

/-- A separator for a proper inclusion, on either side. -/
def Gap (D : Set ℝ) (a b : ℝ) (S : Set ℝ) : Prop :=
  (∃ d ∈ D, a < d ∧ ∀ x ∈ S, d ≤ x) ∨ (∃ d ∈ D, d < b ∧ ∀ x ∈ S, x ≤ d)

def Valid {D : Set ℝ} (limits : Bool) : (ℝ → ℝ) → List (Letter D) → Prop
  | _, [] => True
  | f, (n,u,c,v) :: w =>
      u.val < c.val ∧ c.val < v.val ∧ Gap D u v (sample limits (f^[n+2]) w) ∧
      Turns (f^[n+2]) (sample limits f ((n,u,c,v)::w)) c ∧
      Valid limits (f^[n+2]) w

def Pass (D : Set ℝ) (limits : Bool) (f : ℝ → ℝ) (k : ℕ) : Prop :=
  ∃ w : List (Letter D), w.length = k ∧ Valid limits f w ∧
    sample limits f w ⊆ Icc 0 1 ∧ Gap D 0 1 (sample limits f w)

def logistic (p x : ℝ) := p * x * (1 - x)

theorem main :
    (∀ f, Unimodal f → (∃ D, Net f D) ∧
      ∀ D, Net f D → ∀ limits : Bool, (limits = true ∨ ContinuousOn f (Icc 0 1)) →
        ∀ k, Depth k f 0 1 ↔ Pass D limits f k) ∧
    (∀ p ∈ Ioc (0 : ℝ) 4, Unimodal (logistic p) ∧ Continuous (logistic p)) ∧
    (¬ Depth 1 (logistic 4) 0 1) ∧
    (∀ ε : ℝ, 0 < ε → ∃ p ∈ Ioo (max 0 (4-ε)) 4, ∀ k, Depth k (logistic p) 0 1) := by
  sorry

end
end OMA.S_mo_347886
