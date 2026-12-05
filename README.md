# Academic and research website

Source for [armanasq.github.io](https://armanasq.github.io/), built with Hugo and deployed through GitHub Pages.

The site presents academic publications, research software, teaching, professional experience and selected project records. Content is maintained in Markdown with Hugo front matter; published static assets and project pages remain under their existing paths.

## Development

The deployment workflow [.github/workflows/hugo.yaml](.github/workflows/hugo.yaml) specifies Hugo Extended 0.111.3, Sass, recursive submodule checkout and a production build. Use the same Hugo version and inspect the workflow before changing the theme or build dependencies.

```sh
git clone --recurse-submodules https://github.com/Armanasq/Armanasq.github.io.git
cd Armanasq.github.io
hugo server
```

For production build verification, run `hugo --gc --minify` with the same build dependencies and review the generated pages. A clean local build was not independently verified as part of this documentation change.

## Content structure

- `content/_index.md`: homepage and research selection.
- `content/about-me/_index.md`: experience.
- `content/project/`: individual project records.
- `config/_default/`: site, menu and theme configuration.
- `.github/workflows/hugo.yaml`: build, publication checks and Pages deployment.

Before publication, check front matter, navigation, external links, generated assets and the visibility of referenced resources. The website is public; do not include private research records, client data, credentials or material without publication rights.

See [LICENSE.md](LICENSE.md) for the site's licence. Publications, images, datasets and third-party assets may have separate terms.
