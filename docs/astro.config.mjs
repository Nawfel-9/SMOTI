import { defineConfig } from 'astro/config';
import starlight from '@astrojs/starlight';

export default defineConfig({
  site: 'https://nawfel-9.github.io',
  base: '/SMOTI',
  trailingSlash: 'always',
  integrations: [
    starlight({
      title: "SMOTI",
      description: "Regression trees that contain straight lines.",
      logo: { src: './src/assets/mark.svg', alt: '' },
      locales: {
        root: { label: 'English', lang: 'en' },
        fr: { label: 'Français', lang: 'fr' },
      },
      favicon: '/favicon.svg',
      social: [{ icon: 'github', label: 'Source code', href: 'https://github.com/Nawfel-9/SMOTI' }],
      customCss: [
        '@fontsource-variable/stix-two-text/wght.css',
        '@fontsource-variable/stix-two-text/wght-italic.css',
        '@fontsource-variable/ibm-plex-sans/wght.css',
        '@fontsource/ibm-plex-mono/400.css',
        'katex/dist/katex.min.css',
        './src/styles/report.css',
      ],
      sidebar: [
        {
          label: "Report", translations: { fr: "Rapport" },
          items: [
            { label: "Summary", translations: { fr: "Résumé" }, slug: "index" },
            { label: "1  The idea", translations: { fr: "1  L’idée" }, slug: "report/idea" },
            { label: "2  The algorithm", translations: { fr: "2  L’algorithme" }, slug: "report/algorithm" },
            { label: "3  Results", translations: { fr: "3  Résultats" }, slug: "report/results" },
            { label: "4  Discussion", translations: { fr: "4  Discussion" }, slug: "report/discussion" },
          ],
        },
        {
          label: "Using the project", translations: { fr: "Utiliser le projet" },
          items: [
            { label: "Install and use", translations: { fr: "Installer et utiliser" }, slug: "guide/use" },
          ],
        },
      ],
    }),
  ],
});
