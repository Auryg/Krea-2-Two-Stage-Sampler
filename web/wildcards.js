import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { ComfyWidgets } from "../../scripts/widgets.js";

app.registerExtension({
    name: "Ashen3.Wildcards",
    nodeCreated(node) {
        if (node.comfyClass !== "AshenWildcard") return;

        const text = node.widgets.find((widget) => widget.name === "text");
        const placeholder = "Select a wildcard to insert";
        const select = node.addWidget("combo", "insert_wildcard", placeholder, (name) => {
            if (name === placeholder) return;
            const token = `__${name}__`;
            const input = text.inputEl;
            if (input) {
                const start = input.selectionStart;
                const end = input.selectionEnd;
                text.value = text.value.slice(0, start) + token + text.value.slice(end);
                input.focus();
                input.setSelectionRange(start + token.length, start + token.length);
            } else {
                text.value += token;
            }
            text.callback?.(text.value);
            select.value = placeholder;
            app.graph.setDirtyCanvas(true, true);
        }, { values: [placeholder], serialize: false });

        const refresh = async () => {
            try {
                const response = await api.fetchApi("/ashen3/wildcards", { cache: "no-store" });
                if (!response.ok) throw new Error(`HTTP ${response.status}`);
                select.options.values = [placeholder, ...await response.json()];
                button.name = "Refresh wildcards";
            } catch (error) {
                button.name = "Refresh failed — click to retry";
                console.error("Could not refresh Ashen wildcards:", error);
            }
            app.graph.setDirtyCanvas(true, true);
        };
        const button = node.addWidget("button", "Refresh wildcards", null, refresh, { serialize: false });
        const output = ComfyWidgets.STRING(node, "generated_text", ["STRING", { multiline: true }], app).widget;
        output.inputEl.readOnly = true;
        output.options.serialize = false;
        output.value = node.properties.ashen3_generated_text ?? "";
        const usedSeed = ComfyWidgets.STRING(node, "used_seed", ["STRING", {}], app).widget;
        usedSeed.disabled = true;
        usedSeed.options.serialize = false;
        usedSeed.value = node.properties.ashen3_seed ?? "";

        const onExecuted = node.onExecuted;
        node.onExecuted = function (message) {
            onExecuted?.apply(this, arguments);
            output.value = message.text[0];
            this.properties.ashen3_generated_text = output.value;
            usedSeed.value = message.seed?.[0] ?? "";
            this.properties.ashen3_seed = usedSeed.value;
            app.graph.setDirtyCanvas(true, true);
        };
        node.setSize([Math.max(node.size[0], 400), Math.max(node.size[1], 360)]);
        void refresh();
    },
    loadedGraphNode(node) {
        if (node.comfyClass !== "AshenWildcard") return;
        node.widgets.find(w => w.name === "generated_text").value = node.properties.ashen3_generated_text ?? "";
        node.widgets.find(w => w.name === "used_seed").value = node.properties.ashen3_seed ?? "";
    },
});
