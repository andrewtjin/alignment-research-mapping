from armap.text import doc_abstract, forum_abstract, paragraphs, specter_input


def words(n: int, tag: str = "w") -> str:
    return " ".join(f"{tag}{i}" for i in range(n))


def test_short_paragraphs_dropped():
    text = "Hi\n\n" + words(10, "a") + "\n\nok.\n\n" + words(10, "b")
    assert paragraphs(text) == [words(10, "a"), words(10, "b")]


def test_minimum_two_paragraphs_even_when_first_is_long():
    text = "\n\n".join([words(300, "a"), words(10, "b"), words(10, "c")])
    assert forum_abstract(text) == "\n\n".join([words(300, "a"), words(10, "b")])


def test_stops_once_200_words_accumulated():
    paras = [words(80, t) for t in "abcdef"]
    out = forum_abstract("\n\n".join(paras))
    assert out == "\n\n".join(paras[:3])  # 80, 160, 240 >= 200


def test_at_most_five_paragraphs():
    paras = [words(10, t) for t in "abcdefgh"]
    assert forum_abstract("\n\n".join(paras)) == "\n\n".join(paras[:5])


def test_blank_lines_with_whitespace_split():
    text = words(10, "a") + "\n   \n" + words(10, "b")
    assert forum_abstract(text) == words(10, "a") + "\n\n" + words(10, "b")


def test_empty_and_none():
    assert forum_abstract(None) == ""
    assert forum_abstract("") == ""
    assert forum_abstract("tiny\n\nshort") == ""


def test_specter_input_concatenation():
    assert specter_input("Title", "Abstract", "[SEP]") == "Title[SEP]Abstract"
    assert specter_input(" T ", None, "<s>") == "T<s>"


def test_doc_abstract_prefers_author_abstract():
    assert doc_abstract("given", words(50)) == "given"
    assert doc_abstract(None, words(10, "a") + "\n\n" + words(10, "b")).startswith("a0")
    assert doc_abstract(float("nan"), "") == ""
