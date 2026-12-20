"""A minimal NumPy demonstration of the geometry, with no pretrained model."""
import numpy as np
from sound_keys import insert, make_space


def normalize(a):
    return a / np.linalg.norm(a, axis=1, keepdims=True)


def example():
    rng = np.random.default_rng(732)
    references = rng.normal(size=(4, 128))
    query = 0.3 * references[1] + rng.normal(size=128)
    words = rng.normal(size=(4, 96))
    prompt = rng.normal(size=(18, 96))
    positions = [2, 5, 8, 11, 14]
    labels = 'ACDB'
    native = float(np.median(np.linalg.norm(words, axis=1)))
    space = make_space(references, words, scale=5 * native, ids=['q1', 'q2', 'q3', 'q4'])
    slots = space.sequence(query)
    model_input = insert(prompt, positions, slots)
    print('Embedded prompt', model_input.shape, 'with', len(positions), 'audio slots')
    # Independent cosine check. No language model is used in this example.
    x = normalize(np.vstack([references, query]))
    centered = normalize(x - x[:-1].mean(0))
    after = normalize(model_input[positions])
    before_scores = centered[:-1] @ centered[-1]
    after_scores = after[:-1] @ after[-1]
    np.testing.assert_array_equal(np.argsort(before_scores), np.argsort(after_scores))
    print('Centered audio cosine', np.round(before_scores, 3))
    print('Cosine in slots     ', np.round(after_scores, 3))
    print('Both nearest to reference', int(np.argmax(after_scores)) + 1,
          'which has temporary label', labels[int(np.argmax(after_scores))])


if __name__ == '__main__':
    example()
