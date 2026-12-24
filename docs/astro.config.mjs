import { defineConfig } from 'astro/config';
import starlight from '@astrojs/starlight';

export default defineConfig({
  site: 'https://nawfel-9.github.io',
  base: '/Eng_Bench',
  trailingSlash: 'always',
  integrations: [
    starlight({
      title: "Eng_Bench",
      description: "A benchmark of local vision-language models on electrical engineering diagrams.",
      logo: { src: './src/assets/mark.svg', alt: '' },
      locales: {
        root: { label: 'English', lang: 'en' },
        fr: { label: 'Français', lang: 'fr' },
      },
      favicon: '/favicon.svg',
      social: [{ icon: 'github', label: 'Source code', href: 'https://github.com/Nawfel-9/Eng_Bench' }],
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
            { label: "1  The task", translations: { fr: "1  La tâche" }, slug: "report/task" },
            { label: "2  From question to answer", translations: { fr: "2  De la question à la réponse" }, slug: "report/pipeline" },
            { label: "3  Scoring", translations: { fr: "3  Notation" }, slug: "report/scoring" },
            { label: "4  Discussion", translations: { fr: "4  Discussion" }, slug: "report/discussion" },
          ],
        },
        {
          label: "Using the project", translations: { fr: "Utiliser le projet" },
          items: [
            { label: "Install and run", translations: { fr: "Installer et lancer" }, slug: "guide/run" },
            { label: "Models and options", translations: { fr: "Modèles et options" }, slug: "guide/models" },
          ],
        },
      ],
    }),
  ],
});
