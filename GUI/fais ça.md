Pour obtenir un rendu sobre et futuriste (géométrique, contrasté, lisible, sans néons agressifs) tout en respectant les garde-fous de GUI.md (ne renommer aucun elem_id, ne pas casser les boutons déplacés par main.js ni test_app_ui_builds.py), voici comment intervenir proprement sur 3 fichiers.
1. Changer la police et la palette de base (libs/ktem/ktem/assets/theme.py)
Dans libs/ktem/ktem/assets/theme.py, KotaemonTheme hérite de gradio.themes.Soft. Pour sortir de l'aspect arrondi/violet de Soft, on peut :
Police principale : Space Grotesk (géométrique, moderne, très technologique tout en restant confortable pour lire de longues réponses RAG et des tableaux) — ou Plus Jakarta Sans / Sora si vous voulez quelque chose d'un peu plus doux[2][3]. (Évitez des polices trop typées « sci-fi » comme Orbitron sur le corps de texte : elles fatiguent vite la lecture dans Unified search et Chat. Vous pouvez en revanche réserver Rajdhani ou Chakra Petch uniquement aux titres/onglets en CSS.)
Police monospace (traces, JSON, citations techniques) : JetBrains Mono (ou IBM Plex Mono)[4].
Rayons & couleurs : passer à radius_size=sizes.radius_sm (coins nets 4–6px), une base neutre froide (colors.slate), et un accent acier/cyan sobre (colors.sky ou colors.cyan)[5].
Adaptez KotaemonTheme.__init__ dans libs/ktem/ktem/assets/theme.py (en conservant les paramètres existants de sa signature si app.py en passe) :
Python
Note hors-ligne / Docker isolé : GoogleFont(...) demande au navigateur de charger la police depuis Google Fonts[5]. Si votre serveur tourne sans accès Internet, gardez les fallbacks système ci-dessus ou ajoutez les fichiers .woff2 en local avec @font-face dans main.css (dans un dossier autorisé par ALLOWED_PATHS dans app.py)[6].
2. Design futuriste des boutons, onglets et surfaces (libs/ktem/ktem/assets/css/main.css)
Ne supprimez pas le contenu existant de main.css (il contient --main-area-height et les règles liées aux elem_id). Ajoutez plutôt ce bloc à la fin de libs/ktem/ktem/assets/css/main.css pour affiner le design des boutons, onglets et champs en modes White et Dark :
CSS
3. Ajouter le choix Dark / White persistant (libs/ktem/ktem/assets/js/main.js)
Dans Gradio 4.39, le mode sombre s'active/désactive côté client via la classe CSS .dark sur document.body (et éventuellement sur <gradio-app> / <html>)[7][8][9].
Le moyen le plus sûr (sans modifier main.py, donc sans aucun risque pour test_app_ui_builds.py ni pour les 3 modes démo, SSO, simple) est d'injecter le bouton directement dans libs/ktem/ktem/assets/js/main.js, à la fin du fichier, avec sauvegarde dans localStorage :
JavaScript
Alternative si vous préférez un composant Gradio natif : vous pouvez aussi ajouter un gr.Button("☾ / ☀", elem_id="brained-theme-toggle", scale=0) dans libs/ktem/ktem/main.py et le câbler sans appel serveur via .click(fn=None, inputs=None, outputs=None, js="() => window.toggleBrainedTheme()")[7]. Dans ce cas, supprimez simplement mountToggleButton() de main.js.

