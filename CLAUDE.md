# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A personal academic website served by GitHub Pages at `avagr.github.io`, built with Jekyll 3 from the [luost26/academic-homepage](https://github.com/luost26/academic-homepage) template. There is no theme gem, no Sass, and no npm: every layout and include lives in this repo, and Bootstrap 4.6, jQuery, Font Awesome, Academicons, KaTeX, Masonry and Prism are loaded from CDNs in the layout files.

## Commands

```bash
bundle install            # first time only; Gemfile.lock is gitignored
bundle exec jekyll serve  # preview at http://localhost:4000 + baseurl, rebuilds on change
bundle exec jekyll build  # one-off build into _site/
```

- `_config.yml` is not reloaded by `jekyll serve`; restart the server after editing it.
- There are no tests, linter, or CI workflow. A clean `jekyll build` is the only check.
- Deployment is GitHub Pages building from the repository (enabled in repo settings).

## Architecture

### Content lives in data files and collections, not in pages

The top-level pages (`index2.html`, `publications.html`, `blog.html`, `showcase.html`) are thin Liquid templates that render data from two places:

- `_data/profile.yml`: name, positions, contact links, bio (raw HTML), education, experience, awards.
- `_data/display.yml`: toggles for homepage sections, number of news items, footer text.
- `_data/navigation.yml`: navbar entries. An entry's `name` must equal the page's `navbar_title` front matter or the active-page highlight breaks.
- `_data/authors.yml`: author registry used by publications (see below).
- Collections declared in `_config.yml`: `publications`, `news`, `showcase`, `posts`.

Only `posts` produce their own pages. Publications, news, and showcase items are never output individually; they exist only as entries rendered inside the listing pages. Subdirectories inside a collection (`_publications/2023/`, `_showcase/cats/`) are for organisation only.

### Collection front matter

**Publications** (`_publications/**/*.md`, body unused):
- `date` controls ordering and the year grouping on `publications.html`; `pub_date` is the string shown to readers.
- `selected: true` puts the item in the homepage "Selected Publications" card.
- The venue line is assembled as `pub_pre` + *`pub`* + `pub_post` + `pub_date` + `pub_last`. `pub_last` takes raw HTML and is used for badges such as "Spotlight".
- `abstract` is meant to be a one or two sentence TL;DR. HTML and `$...$` math work.
- `cover` is optional. Without it, `assets/js/bubble_visual_hash.js` draws an SVG derived from the document id, so renaming or moving the file changes the picture.
- `links` is a map of label to URL, or label to `{url, target}`.
- `semantic_scholar_id` enables a citation-count badge, fetched in the browser from the Semantic Scholar API and cached in `localStorage` for an hour.
- `authors` is a list of keys into `_data/authors.yml`. A trailing `*` marks equal contribution, `#` corresponding author, `*#` both; the suffix is stripped before the lookup. A registry entry can set `url`, `bold` (used for the site owner), and `name` (display name, for telling apart two people with the same name via distinct keys). Authors missing from the registry render as plain text.

**News** (`_news/*.md`): `title` (HTML allowed) and `date` only; body unused.

**Showcase** (`_showcase/**/*.md`): body is raw HTML/Liquid placed in a Masonry grid. `show: true` is required for the card to appear. `width` is 1 to 12 Bootstrap columns. `group` sets the section heading. `class` replaces the default card wrapper classes. Cards sort by `date` descending, and groups appear in the order of their newest card.

**Posts** (`_posts/YYYY-MM-DD-slug.md`): need `layout: blog_post`; `tags` is optional. The table of contents is built in the browser from `h1` to `h3` by `assets/js/blog.js`.

### Layouts

- `default`: navbar, container, footer. Front matter `container_class` and `body_attr` customise the container width and `<body>` attributes.
- `blog_post`: a complete standalone HTML document, not a child of `default`. Its `<head>` and script list are a copy of `default`'s with Prism, `blog.css` and `blog.js` added, so any change to CDN dependencies or shared scripts has to be made in both files.
- `prompt`: bare page used by `404.html`.

`index2.html` (two columns: `profile_card_mini` plus `profile_card_bio_only`) and `index.html` (single column: `profile_card`) are alternative homepages rendering the same data.

### Things that bite

- `_includes/widgets/publication_item.html` contains the publication markup twice, once for `md` and wider screens and once for mobile. Edit both blocks.
- Every internal link and asset path goes through the `relative_url` filter, so `baseurl` in `_config.yml` must match the path the site is served from. This repo is a user site served from the domain root, so the correct value is `""`. The homepage includes `widgets/debug_url.html` and `widgets/debug_repo_name.html`, which show a warning banner in the browser when the served path and `baseurl` disagree.
- Lazy-loaded images use class `lazy` with `data-src` and the placeholder `/assets/images/empty_300x200.png` as `src`; `assets/js/common.js` wires this up with jQuery Lazy. A `div.lazy` gets the image as a background.
- The `encode_email` filter in the profile cards comes from the `jekyll-email-protect` plugin.
- Math is rendered by KaTeX auto-render on every page with `$...$` and `$$...$$` delimiters, so a literal dollar sign in content can be picked up as math.
