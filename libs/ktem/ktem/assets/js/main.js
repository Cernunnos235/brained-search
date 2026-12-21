function run() {
  let main_parent = document.getElementById("chat-tab").parentNode;

  main_parent.childNodes[0].classList.add("header-bar");
  main_parent.style = "padding: 0; margin: 0";
  main_parent.parentNode.style = "gap: 0";
  main_parent.parentNode.parentNode.style = "padding: 0";

  // brand block at the left of the top bar ("BRAINED / RESEARCH SYSTEM")
  const nav_bar = main_parent.childNodes[0];
  if (!nav_bar.querySelector(".brand")) {
    const brand = document.createElement("div");
    brand.className = "brand";
    brand.innerHTML =
      '<span class="brand-name">BRAINED</span>' +
      '<span class="brand-sub">RESEARCH SYSTEM</span>';
    nav_bar.insertBefore(brand, nav_bar.firstChild);
  }

  // system status at the right of the top bar
  if (!nav_bar.querySelector(".header-version")) {
    const version_node = document.createElement("p");
    version_node.className = "header-version";
    version_node.innerHTML = "v" + "KH_APP_VERSION";
    nav_bar.appendChild(version_node);
  }

  // theme toggle at the far right of the top bar (visible on every tab)
  const dark_button = document.getElementById("toggle-dark-button");
  if (dark_button) {
    nav_bar.appendChild(dark_button);
  }

  // « Travail » à gauche, « Système » à droite : Gradio 4.39 donne à chaque
  // bouton d'onglet l'identifiant `<elem_id du Tab>-button` (Tabs.svelte), donc
  // ils sont identifiables sans dépendre de leur ordre. Le premier onglet
  // système visible porte la poussée à droite ; Resources peut manquer (mode
  // démo ou SSO), Settings prend alors le relais. Un MutationObserver couvre
  // les changements de visibilité d'onglets (flux login) et re-rendus : il ne
  // touche qu'aux classes, jamais à l'ordre des boutons gérés par Svelte.
  if (!globalThis.brainedHeaderGroups) {
    const findTabButton = (nav, tab_id, label) =>
      nav.querySelector("#" + tab_id + "-button") ||
      Array.from(nav.querySelectorAll("button")).find(
        (button) => button.textContent.trim() === label
      ) ||
      null;

    const applyHeaderGroups = () => {
      const nav = document.querySelector(".header-bar");
      if (!nav) return;
      nav.querySelectorAll("button").forEach((button) => {
        button.classList.remove(
          "header-system-start",
          "system-tab",
          "header-help-link"
        );
      });

      const system_buttons = ["resources-tab", "settings-tab"]
        .map((tab_id) =>
          findTabButton(
            nav,
            tab_id,
            tab_id === "resources-tab" ? "Resources" : "Settings"
          )
        )
        .filter((button) => button && button.getClientRects().length > 0);
      system_buttons.forEach((button) => button.classList.add("system-tab"));
      if (system_buttons.length > 0) {
        system_buttons[0].classList.add("header-system-start");
      }

      // Help devient un lien discret à droite (le bouton Gradio est conservé :
      // il ouvre toujours l'onglet Help).
      const help_button = findTabButton(nav, "help-tab", "Help");
      if (help_button) {
        help_button.classList.add("header-help-link");
      }
    };

    globalThis.brainedHeaderGroups = {
      apply: applyHeaderGroups,
      observer: null,
    };
  }
  const header_groups = globalThis.brainedHeaderGroups;
  header_groups.apply();
  if (header_groups.observer) {
    header_groups.observer.disconnect();
  }
  header_groups.observer = new MutationObserver(() => header_groups.apply());
  header_groups.observer.observe(nav_bar, { childList: true });

  // add favicon
  const favicon = document.createElement("link");
  // set favicon attributes
  favicon.rel = "icon";
  favicon.type = "image/svg+xml";
  favicon.href = "/favicon.ico";
  document.head.appendChild(favicon);

  // setup conversation dropdown placeholder
  let conv_dropdown = document.querySelector("#conversation-dropdown input");
  conv_dropdown.placeholder = "Browse conversation";

  // move info-expand-button
  let info_expand_button = document.getElementById("info-expand-button");
  let chat_info_panel = document.getElementById("info-expand");
  chat_info_panel.insertBefore(
    info_expand_button,
    chat_info_panel.childNodes[2]
  );

  // move toggle-side-bar button
  let chat_expand_button = document.getElementById("chat-expand-button");
  let chat_column = document.getElementById("main-chat-bot");
  let conv_column = document.getElementById("conv-settings-panel");

  // move setting close button
  let setting_tab_nav_bar = document.querySelector("#settings-tab .tab-nav");
  let setting_close_button = document.getElementById("save-setting-btn");
  if (setting_close_button) {
    setting_tab_nav_bar.appendChild(setting_close_button);
  }

  // la colonne de gauche porte les conversations, l'agent, le modèle, les
  // collections et les réglages du chat : 320 px (voir main.css)
  let default_conv_column_min_width = "min(320px, 100%)";
  conv_column.style.minWidth = default_conv_column_min_width;

  globalThis.toggleChatColumn = () => {
    /* get flex-grow value of chat_column */
    let flex_grow = conv_column.style.flexGrow;
    if (flex_grow == "0") {
      conv_column.style.flexGrow = "1";
      conv_column.style.minWidth = default_conv_column_min_width;
    } else {
      conv_column.style.flexGrow = "0";
      conv_column.style.minWidth = "0px";
    }
  };

  chat_column.insertBefore(chat_expand_button, chat_column.firstChild);

  // « Chat settings » (citations, mindmap) vit dans la colonne de gauche, avec
  // ses libellés : plus rien à déplacer dans le panneau central
  // move share conv checkbox
  let report_div = document.querySelector(
    "#report-accordion > div:nth-child(3) > div:nth-child(1)"
  );
  let share_conv_checkbox = document.getElementById("is-public-checkbox");
  if (share_conv_checkbox) {
    report_div.insertBefore(share_conv_checkbox, report_div.querySelector("button"));
  }

  // clpse
  globalThis.clpseFn = (id) => {
    var obj = document.getElementById("clpse-btn-" + id);
    obj.classList.toggle("clpse-active");
    var content = obj.nextElementSibling;
    if (content.style.display === "none") {
      content.style.display = "block";
    } else {
      content.style.display = "none";
    }
  };

  // store info in local storage
  globalThis.setStorage = (key, value) => {
    localStorage.setItem(key, value);
  };
  globalThis.getStorage = (key, value) => {
    item = localStorage.getItem(key);
    return item ? item : value;
  };
  globalThis.removeFromStorage = (key) => {
    localStorage.removeItem(key);
  };

  // Function to scroll to given citation with ID
  // Sleep function using Promise and setTimeout
  function sleep(ms) {
    return new Promise((resolve) => setTimeout(resolve, ms));
  }

  globalThis.scrollToCitation = async (event) => {
    event.preventDefault(); // Prevent the default link behavior
    var citationId = event.target.getAttribute("id");

    await sleep(100); // Sleep for 100 milliseconds

    // check if modal is open
    var modal = document.getElementById("pdf-modal");
    var citation = document.querySelector('mark[id="' + citationId + '"]');

    if (modal.style.display == "block") {
      // trigger on click event of PDF Preview link
      var detail_elem = citation;
      // traverse up the DOM tree to find the parent element with tag detail
      while (detail_elem.tagName.toLowerCase() != "details") {
        detail_elem = detail_elem.parentElement;
      }
      detail_elem.getElementsByClassName("pdf-link").item(0).click();
    } else {
      if (citation) {
        citation.scrollIntoView({ behavior: "smooth" });
      }
    }
  };

  globalThis.fullTextSearch = () => {
    // Assign text selection event to last bot message
    var bot_messages = document.querySelectorAll(
      "div#main-chat-bot div.message-row.bot-row"
    );
    var last_bot_message = bot_messages[bot_messages.length - 1];

    // check if the last bot message has class "text_selection"
    if (last_bot_message.classList.contains("text_selection")) {
      return;
    }

    // assign new class to last message
    last_bot_message.classList.add("text_selection");

    // Get sentences from evidence div
    var evidences = document.querySelectorAll(
      "#html-info-panel > div:last-child > div > details.evidence div.evidence-content"
    );
    console.log("Indexing evidences", evidences);

    const segmenterEn = new Intl.Segmenter("en", { granularity: "sentence" });
    // Split sentences and save to all_segments list
    var all_segments = [];
    for (var evidence of evidences) {
      // check if <details> tag is open
      if (!evidence.parentElement.open) {
        continue;
      }
      var markmap_div = evidence.querySelector("div.markmap");
      if (markmap_div) {
        continue;
      }

      var evidence_content = evidence.textContent.replace(/[\r\n]+/g, " ");
      sentence_it = segmenterEn.segment(evidence_content)[Symbol.iterator]();
      while ((sentence = sentence_it.next().value)) {
        segment = sentence.segment.trim();
        if (segment) {
          all_segments.push({
            id: all_segments.length,
            text: segment,
          });
        }
      }
    }

    let miniSearch = new MiniSearch({
      fields: ["text"], // fields to index for full-text search
      storeFields: ["text"],
    });

    // Index all documents
    miniSearch.addAll(all_segments);

    last_bot_message.addEventListener("mouseup", () => {
      let selection = window.getSelection().toString();
      let results = miniSearch.search(selection);

      if (results.length == 0) {
        return;
      }
      let matched_text = results[0].text;
      console.log("query\n", selection, "\nmatched text\n", matched_text);

      var evidences = document.querySelectorAll(
        "#html-info-panel > div:last-child > div > details.evidence div.evidence-content"
      );
      // check if modal is open
      var modal = document.getElementById("pdf-modal");

      // convert all <mark> in evidences to normal text
      evidences.forEach((evidence) => {
        evidence.querySelectorAll("mark").forEach((mark) => {
          mark.outerHTML = mark.innerText;
        });
      });

      // highlight matched_text in evidences
      for (var evidence of evidences) {
        var evidence_content = evidence.textContent.replace(/[\r\n]+/g, " ");
        if (evidence_content.includes(matched_text)) {
          // select all p and li elements
          paragraphs = evidence.querySelectorAll("p, li");
          for (var p of paragraphs) {
            var p_content = p.textContent.replace(/[\r\n]+/g, " ");
            if (p_content.includes(matched_text)) {
              p.innerHTML = p_content.replace(
                matched_text,
                "<mark>" + matched_text + "</mark>"
              );
              console.log("highlighted", matched_text, "in", p);
              if (modal.style.display == "block") {
                // trigger on click event of PDF Preview link
                var detail_elem = p;
                // traverse up the DOM tree to find the parent element with tag detail
                while (detail_elem.tagName.toLowerCase() != "details") {
                  detail_elem = detail_elem.parentElement;
                }
                detail_elem.getElementsByClassName("pdf-link").item(0).click();
              } else {
                p.scrollIntoView({ behavior: "smooth", block: "center" });
              }
              break;
            }
          }
        }
      }
    });
  };

  globalThis.spawnDocument = (content, options) => {
    let opt = {
      window: "",
      closeChild: true,
      childId: "_blank",
    };
    Object.assign(opt, options);
    // minimal error checking
    if (
      content &&
      typeof content.toString == "function" &&
      content.toString().length
    ) {
      let child = window.open("", opt.childId, opt.window);
      child.document.write(content.toString());
      if (opt.closeChild) child.document.close();
      return child;
    }
  };

  globalThis.fillChatInput = (event) => {
    let chatInput = document.querySelector("#chat-input textarea");
    // fill the chat input with the clicked div text
    chatInput.value = "Explain " + event.target.textContent;
    var evt = new Event("change");
    chatInput.dispatchEvent(new Event("input", { bubbles: true }));
    chatInput.focus();
  };

  // Settings → Provider settings : libellé du bouton d'ajout du tableau des
  // modèles.
  //
  // Gradio 4.39 écrit ce libellé dans son front-end (i18n « dataframe.new_row »
  // = « New row ») : aucun argument Python ne le change. Le tableau porte un
  // `elem_id` (« provider-models-<fournisseur> ») et ses cartes sont montées par
  // `gr.render`, donc après le chargement : un MutationObserver, posé une seule
  // fois, renomme le bouton à chaque rendu. Le bouton « New column » n'est pas
  // rendu du tout (col_count fixe côté Python).
  if (!globalThis.brainedProviderModelsMounted) {
    globalThis.brainedProviderModelsMounted = true;
    const relabelModelsGrid = () => {
      document
        .querySelectorAll('[id^="provider-models-"]')
        .forEach((grid) => {
          grid.querySelectorAll(".controls-wrap button").forEach((button) => {
            if (button.textContent.trim() !== "New row") return;
            // on ne remplace que le texte : l'icône (un <svg>) reste en place
            button.childNodes.forEach((node) => {
              if (node.nodeType === Node.TEXT_NODE && node.textContent.trim()) {
                node.textContent = "Add model";
              }
            });
          });
        });
    };
    const settingsTab = document.getElementById("settings-tab");
    if (settingsTab) {
      relabelModelsGrid();
      new MutationObserver(relabelModelsGrid).observe(settingsTab, {
        childList: true,
        subtree: true,
      });
    }
  }

  // Thème clair / sombre mémorisé dans le navigateur.
  //
  // Le bouton existe déjà (`elem_id="toggle-dark-button"`, page Chat) et son
  // `js=` côté Python bascule la classe `dark` du `body` sans retenir le choix :
  // au rechargement, l'utilisateur retombait en clair. On reprend donc la
  // bascule ici, en un seul endroit, et on l'enregistre. Interception en phase
  // de capture : elle passe avant le gestionnaire Gradio du bouton, donc une
  // seule bascule et aucun aller-retour serveur.
  const THEME_KEY = "brained-theme";

  const applyTheme = (theme) => {
    const dark = theme === "dark";
    document.body.classList.toggle("dark", dark);
    const button = document.getElementById("toggle-dark-button");
    if (button) {
      button.setAttribute("aria-pressed", dark ? "true" : "false");
      button.title = dark ? "Switch to light mode" : "Switch to dark mode";
    }
  };

  globalThis.toggleBrainedTheme = () => {
    const theme = document.body.classList.contains("dark") ? "light" : "dark";
    applyTheme(theme);
    try {
      localStorage.setItem(THEME_KEY, theme);
    } catch (e) {
      // stockage refusé (navigation privée) : le choix ne survivra pas, l'écran
      // reste juste
    }
    return theme;
  };

  const savedTheme = (() => {
    try {
      return localStorage.getItem(THEME_KEY);
    } catch (e) {
      return null;
    }
  })();
  // Sans choix enregistré, on suit le système : c'est le seul défaut qui ne
  // surprend personne dans les deux cas.
  const systemDark =
    window.matchMedia &&
    window.matchMedia("(prefers-color-scheme: dark)").matches;
  applyTheme(savedTheme || (systemDark ? "dark" : "light"));

  // Gradio peut réexécuter ce fichier (reconnexion, re-rendu) : sans ce verrou,
  // le même clic serait traité deux fois et le thème reviendrait au départ.
  if (!globalThis.brainedThemeMounted) {
    globalThis.brainedThemeMounted = true;
    document.addEventListener(
      "click",
      (event) => {
        const target = event.target;
        if (
          !target ||
          typeof target.closest != "function" ||
          !target.closest("#toggle-dark-button")
        ) {
          return;
        }
        event.preventDefault();
        event.stopPropagation();
        globalThis.toggleBrainedTheme();
      },
      true
    );
  }
}
