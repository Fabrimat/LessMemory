# Note format

LessMemory stores knowledge as ordinary Markdown files. Any editor, git, grep or
static-site tool can work with them; the index is rebuilt from the files at any time.

## Frontmatter

Optional YAML between `---` lines at the very top.

| Key         | Meaning                                                    | Default              |
|-------------|------------------------------------------------------------|----------------------|
| `title`     | Display name, also used to resolve `[[links]]`             | first `# H1`, else file name |
| `type`      | Free-form kind (`note`, `decision`, `person`, ...)         | `note`               |
| `tags`      | List, or comma-separated string                            | none                 |
| `permalink` | Stable identifier, survives moves                          | slug of the title    |

Any other key is kept and indexed as metadata. Malformed frontmatter is not an
error: the file is indexed as plain text.

## Facts

A list item that starts with a bracketed category records a fact:

```markdown
- [decision] Releases are cut from tags only #release
- [gotcha] The staging DB resets every Sunday (ops calendar)
```

Task boxes (`- [ ]`, `- [x]`) and Markdown links (`- [text](url)`) are not facts.
Hashtags inside a fact are stored as its tags.

## Links

Links connect notes into a graph.

```markdown
- depends_on [[Build Pipeline]]
- [[Glossary]]                    (kind defaults to relates_to)

Prose mentioning [[Release Process]] creates a links_to link.
```

Targets match a note's title (case-insensitive) or permalink. Links to notes that do
not exist yet are kept and resolve once the target is written. `[[Target|alias]]`
and `[[Target#heading]]` link to `Target`.

## Sections

Headings split a note into sections. Search ranks sections, so results point at the
relevant part of a long note. Sections over roughly 1200 characters are split
further on paragraph breaks.

## Identifiers

Tools accept any of: the relative path (`ops/release.md`, `.md` optional), the
permalink (`release-process`), or the title (`Release Process`).
