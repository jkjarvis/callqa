import random

import jiwer
import pytest

from callqa.wer import corpus_wer, wer


def test_textbook_example():
    r = wer("i want to cancel my card today", "i want cancel my car today please")
    assert (r.substitutions, r.deletions, r.insertions) == (1, 1, 1)
    assert r.ref_words == 7
    assert r.wer == pytest.approx(3 / 7, abs=1e-6)


def test_two_substitutions_one_insertion():
    r = wer("please block my debit card now", "please lock my credit card right now")
    assert (r.substitutions, r.deletions, r.insertions) == (2, 0, 1)
    assert r.wer == pytest.approx(0.5)


def test_wer_can_exceed_100_percent():
    r = wer("yes", "yes thank you for watching")
    assert r.insertions == 4 and r.wer == pytest.approx(4.0)


def test_normalisation_ignores_case_punct_and_tags():
    r = wer("Hello, [PERSON_NAME] how are you?", "hello how are you")
    assert r.wer == 0


def test_devanagari_tokens():
    r = wer("मेरा कार्ड block हो गया है", "मेरा कार्ड ब्लॉक हो गया")
    assert (r.substitutions, r.deletions) == (1, 1)


@pytest.mark.parametrize("seed", range(30))
def test_matches_jiwer_on_random_strings(seed):
    rnd = random.Random(seed)
    vocab = "a b c d e f g h".split()
    ref = " ".join(rnd.choice(vocab) for _ in range(rnd.randint(1, 25)))
    hyp = " ".join(rnd.choice(vocab) for _ in range(rnd.randint(0, 25)))
    ours = wer(ref, hyp)
    theirs = jiwer.process_words(ref, hyp)
    assert ours.wer == pytest.approx(theirs.wer, abs=1e-6)
    # Total edit count is unique; the S/D/I split can differ between equally short paths.
    assert ours.substitutions + ours.deletions + ours.insertions == \
        theirs.substitutions + theirs.deletions + theirs.insertions


def test_corpus_wer_is_error_weighted():
    tot = corpus_wer([("a b c d", "a b c d"), ("a", "b")])
    assert tot.wer == pytest.approx(1 / 5)
