def format_txt(text, max_length=75):
    words = text.split()
    result = ""
    line = ""

    for word in words:
        if len(line) + len(word) + 1 > max_length:
            result += line + "\n"
            line = word
        else:
            # Add word to current line
            if line:
                line += " " + word
            else:
                line = word
    if line:
        result += line

    return result