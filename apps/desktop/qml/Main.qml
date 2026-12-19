import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import QtQuick.Dialogs
import LionEngine.Desktop

ApplicationWindow {
    id: window

    property bool demoMode: controller.simulation

    function submitPrompt() {
        const accepted = controller.canSend
        controller.sendPrompt(promptInput.text)
        if (accepted) {
            promptInput.text = ""
        }
    }

    function metricValue(key, suffix) {
        if (!controller.telemetry || controller.telemetry[key] === undefined) {
            return "n/d"
        }
        const numberValue = Number(controller.telemetry[key])
        if ((key === "ram_mb" || key === "vram_mb") && numberValue === 0) {
            return "n/d"
        }
        return numberValue.toFixed(1) + (suffix ? " " + suffix : "")
    }

    Theme { id: theme }
    DesktopController { id: controller }

    visible: true
    width: 1280
    height: 800
    minimumWidth: 960
    minimumHeight: 640
    color: theme.background
    title: "LionEngine"

    header: Rectangle {
        implicitHeight: 66
        color: theme.surface

        Rectangle {
            anchors.bottom: parent.bottom
            width: parent.width
            height: 1
            color: theme.border
        }

        RowLayout {
            anchors.fill: parent
            anchors.leftMargin: 22
            anchors.rightMargin: 22
            spacing: 12

            Rectangle {
                Layout.preferredWidth: 38
                Layout.preferredHeight: 38
                radius: 11
                gradient: Gradient {
                    GradientStop { position: 0.0; color: theme.goldHover }
                    GradientStop { position: 1.0; color: theme.gold }
                }

                Text {
                    anchors.centerIn: parent
                    text: "L"
                    color: theme.background
                    font.family: theme.fontFamily
                    font.pixelSize: 22
                    font.weight: Font.Bold
                }
            }

            ColumnLayout {
                spacing: 0
                Text {
                    text: "LIONENGINE"
                    color: theme.text
                    font.family: theme.fontFamily
                    font.pixelSize: 15
                    font.weight: Font.Bold
                    font.letterSpacing: 1.1
                }
                Text {
                    text: "Runtime local para IA"
                    color: theme.textMuted
                    font.family: theme.fontFamily
                    font.pixelSize: 11
                }
            }

            Item { Layout.fillWidth: true }

            StatusPill {
                label: window.demoMode ? "MODO SIMULADO" : "RUNTIME REAL"
                tone: window.demoMode ? "warning" : "success"
            }

            StatusPill {
                label: "OFFLINE"
                tone: "neutral"
            }
        }
    }

    FileDialog {
        id: modelDialog
        title: "Selecionar GGUF local"
        fileMode: FileDialog.OpenFile
        nameFilters: ["Arquivos GGUF (*.gguf)", "Todos os arquivos (*)"]
        onAccepted: controller.loadModel(selectedFile)
    }

    RowLayout {
        anchors.fill: parent
        spacing: 0

        Rectangle {
            Layout.preferredWidth: 190
            Layout.fillHeight: true
            color: theme.surface

            Rectangle {
                anchors.right: parent.right
                width: 1
                height: parent.height
                color: theme.border
            }

            ColumnLayout {
                anchors.fill: parent
                anchors.margins: 16
                spacing: 12

                Text {
                    Layout.leftMargin: 8
                    Layout.topMargin: 8
                    text: "NAVEGAÇÃO"
                    color: theme.textMuted
                    font.family: theme.fontFamily
                    font.pixelSize: 10
                    font.weight: Font.Bold
                    font.letterSpacing: 1.1
                }

                Rectangle {
                    Layout.fillWidth: true
                    Layout.preferredHeight: 42
                    radius: theme.radiusSmall
                    color: theme.goldSoft
                    border.width: 1
                    border.color: theme.gold

                    RowLayout {
                        anchors.fill: parent
                        anchors.leftMargin: 12
                        anchors.rightMargin: 12
                        spacing: 10

                        Rectangle {
                            Layout.preferredWidth: 7
                            Layout.preferredHeight: 7
                            radius: 4
                            color: theme.gold
                        }

                        Text {
                            text: "Chat"
                            color: theme.gold
                            font.family: theme.fontFamily
                            font.pixelSize: 13
                            font.weight: Font.DemiBold
                        }
                    }
                }

                LionButton {
                    Layout.fillWidth: true
                    text: "Selecionar modelo"
                    onClicked: modelDialog.open()
                    Accessible.name: "Selecionar um modelo GGUF local"
                }

                Item { Layout.fillHeight: true }

                Rectangle {
                    Layout.fillWidth: true
                    Layout.preferredHeight: 76
                    radius: theme.radiusMedium
                    color: theme.surfaceRaised
                    border.width: 1
                    border.color: theme.border

                    ColumnLayout {
                        anchors.fill: parent
                        anchors.margins: 12
                        spacing: 5

                        Text {
                            text: "CONEXÃO"
                            color: theme.textMuted
                            font.family: theme.fontFamily
                            font.pixelSize: 10
                            font.weight: Font.Bold
                        }
                        Text {
                            text: "Somente neste dispositivo"
                            color: theme.text
                            font.family: theme.fontFamily
                            font.pixelSize: 12
                            wrapMode: Text.Wrap
                        }
                    }
                }
            }
        }

        Rectangle {
            Layout.fillWidth: true
            Layout.fillHeight: true
            color: theme.background

            ColumnLayout {
                anchors.fill: parent
                anchors.margins: 22
                spacing: 16

                RowLayout {
                    Layout.fillWidth: true
                    spacing: 12

                    ColumnLayout {
                        spacing: 2
                        Text {
                            text: "Chat"
                            color: theme.text
                            font.family: theme.fontFamily
                            font.pixelSize: 24
                            font.weight: Font.DemiBold
                        }
                        Text {
                            text: "Uma sessão local, sem enviar suas mensagens para fora."
                            color: theme.textMuted
                            font.family: theme.fontFamily
                            font.pixelSize: 12
                        }
                    }

                    Item { Layout.fillWidth: true }

                    LionButton {
                        objectName: "clearButton"
                        text: "Limpar"
                        enabled: controller.messages.length > 0
                        onClicked: controller.clearSession()
                        Accessible.name: "Limpar a sessão de chat"
                    }

                    LionButton {
                        objectName: "stopButton"
                        text: "Parar"
                        danger: true
                        enabled: controller.generating
                        onClicked: controller.stopGeneration()
                        Accessible.name: "Parar a geração atual"
                    }
                }

                Rectangle {
                    Layout.fillWidth: true
                    Layout.preferredHeight: 42
                    radius: theme.radiusSmall
                    color: window.demoMode ? theme.warningSoft : theme.successSoft
                    border.width: 1
                    border.color: window.demoMode ? theme.warning : theme.success

                    RowLayout {
                        anchors.fill: parent
                        anchors.leftMargin: 12
                        anchors.rightMargin: 12
                        spacing: 10

                        Rectangle {
                            Layout.preferredWidth: 8
                            Layout.preferredHeight: 8
                            radius: 4
                            color: window.demoMode ? theme.warning : theme.success
                        }

                        Text {
                            Layout.fillWidth: true
                            text: window.demoMode
                                  ? "Modo simulado: respostas, carga e telemetria são fixtures visíveis, não inferência real."
                                  : "Runtime real: a geração usa o modelo local e pode ser cancelada com segurança."
                            color: theme.text
                            font.family: theme.fontFamily
                            font.pixelSize: 12
                            wrapMode: Text.Wrap
                        }
                    }
                }

                Rectangle {
                    Layout.fillWidth: true
                    Layout.preferredHeight: 42
                    radius: theme.radiusSmall
                    color: theme.dangerSoft
                    border.width: 1
                    border.color: theme.danger
                    visible: controller.errorMessage.length > 0

                    Text {
                        anchors.fill: parent
                        anchors.margins: 12
                        text: controller.errorMessage
                        color: theme.danger
                        font.family: theme.fontFamily
                        font.pixelSize: 12
                        wrapMode: Text.Wrap
                    }
                }

                Rectangle {
                    Layout.fillWidth: true
                    Layout.fillHeight: true
                    radius: theme.radiusMedium
                    color: theme.surface
                    border.width: 1
                    border.color: theme.border
                    clip: true

                    ListView {
                        id: messageList
                        objectName: "messageList"
                        anchors.fill: parent
                        anchors.margins: 16
                        clip: true
                        spacing: 12
                        model: controller.messages
                        Accessible.name: "Histórico da conversa"

                        property bool followLatest: true

                        function followEnd() {
                            if (followLatest && !moving && count > 0)
                                positionViewAtEnd()
                        }

                        onContentHeightChanged: Qt.callLater(followEnd)
                        onCountChanged: Qt.callLater(followEnd)
                        onHeightChanged: Qt.callLater(followEnd)
                        onMovementEnded: {
                            followLatest = atYEnd
                            if (followLatest)
                                Qt.callLater(followEnd)
                        }

                        Text {
                            anchors.centerIn: parent
                            width: Math.min(parent.width - 60, 360)
                            visible: messageList.count === 0
                            text: "O canal está pronto.\nEnvie uma mensagem para iniciar uma sessão local."
                            color: theme.textMuted
                            font.family: theme.fontFamily
                            font.pixelSize: 14
                            horizontalAlignment: Text.AlignHCenter
                            wrapMode: Text.Wrap
                        }

                        delegate: MessageBubble {
                            required property var modelData

                            width: Math.min(messageList.width * 0.82,
                                            messageList.width - 24)
                            x: modelData.author === "user" ? messageList.width - width : 0
                            author: modelData.author
                            body: modelData.body
                            pending: modelData.pending
                        }
                    }
                }

                Rectangle {
                    Layout.fillWidth: true
                    Layout.preferredHeight: 128
                    radius: theme.radiusMedium
                    color: theme.surface
                    border.width: 1
                    border.color: promptInput.activeFocus ? theme.gold : theme.border

                    ColumnLayout {
                        anchors.fill: parent
                        anchors.margins: 12
                        spacing: 10

                        TextArea {
                            id: promptInput
                            objectName: "promptInput"
                            Layout.fillWidth: true
                            Layout.fillHeight: true
                            placeholderText: "Escreva uma mensagem..."
                            color: theme.text
                            placeholderTextColor: theme.textMuted
                            selectionColor: theme.gold
                            selectedTextColor: theme.background
                            font.family: theme.fontFamily
                            font.pixelSize: 14
                            wrapMode: TextEdit.Wrap
                            background: Rectangle { color: "transparent" }
                            Accessible.name: "Mensagem para o LionEngine"

                            Keys.onPressed: function(event) {
                                if ((event.key === Qt.Key_Return || event.key === Qt.Key_Enter)
                                    && !(event.modifiers & Qt.ShiftModifier)) {
                                    window.submitPrompt()
                                    event.accepted = true
                                }
                            }
                        }

                        RowLayout {
                            Layout.fillWidth: true
                            spacing: 10

                            Text {
                                text: "Enter envia · Shift+Enter quebra a linha"
                                color: theme.textMuted
                                font.family: theme.fontFamily
                                font.pixelSize: 11
                            }

                            Item { Layout.fillWidth: true }

                            LionButton {
                                objectName: "sendButton"
                                text: "Enviar"
                                primary: true
                                enabled: controller.canSend && promptInput.text.trim().length > 0
                                onClicked: window.submitPrompt()
                                Accessible.name: "Enviar mensagem"
                            }
                        }
                    }
                }
            }
        }

        Rectangle {
            Layout.preferredWidth: 300
            Layout.fillHeight: true
            color: theme.surface

            Rectangle {
                anchors.left: parent.left
                width: 1
                height: parent.height
                color: theme.border
            }

            ScrollView {
                id: inspectorScroll
                anchors.fill: parent
                anchors.margins: 16
                contentWidth: availableWidth
                clip: true

                ColumnLayout {
                    width: inspectorScroll.availableWidth
                    spacing: 14

                    Text {
                        Layout.leftMargin: 4
                        text: "PAINEL LOCAL"
                        color: theme.textMuted
                        font.family: theme.fontFamily
                        font.pixelSize: 10
                        font.weight: Font.Bold
                        font.letterSpacing: 1.1
                    }

                    Rectangle {
                        Layout.fillWidth: true
                        Layout.preferredHeight: 238
                        radius: theme.radiusMedium
                        color: theme.background
                        border.width: 1
                        border.color: theme.border

                        ColumnLayout {
                            anchors.fill: parent
                            anchors.margins: 14
                            spacing: 12

                            RowLayout {
                                Layout.fillWidth: true
                                Text {
                                    text: "Modelo"
                                    color: theme.text
                                    font.family: theme.fontFamily
                                    font.pixelSize: 15
                                    font.weight: Font.DemiBold
                                }
                                Item { Layout.fillWidth: true }
                                StatusPill {
                                    label: controller.modelState
                                    tone: controller.modelState === "Pronto"
                                           ? "success"
                                           : controller.modelState === "Erro"
                                             ? "danger"
                                             : controller.modelState === "Carregando"
                                               ? "warning"
                                               : "neutral"
                                }
                            }

                            Text {
                                Layout.fillWidth: true
                                text: controller.modelPath.length > 0
                                      ? controller.modelPath
                                      : "Nenhum arquivo GGUF selecionado"
                                color: controller.modelPath.length > 0 ? theme.textMuted : theme.textMuted
                                font.family: theme.fontFamily
                                font.pixelSize: 11
                                wrapMode: Text.Wrap
                                maximumLineCount: 3
                                elide: Text.ElideMiddle
                            }

                            Rectangle {
                                Layout.fillWidth: true
                                Layout.preferredHeight: 1
                                color: theme.border
                            }

                            RowLayout {
                                Layout.fillWidth: true
                                spacing: 8

                                LionButton {
                                    objectName: "modelLoadButton"
                                    Layout.fillWidth: true
                                    text: "Selecionar GGUF"
                                    onClicked: modelDialog.open()
                                    Accessible.name: "Selecionar um modelo GGUF local"
                                }

                                LionButton {
                                    objectName: "modelUnloadButton"
                                    text: "Descarregar"
                                    enabled: controller.modelState !== "Nenhum modelo"
                                    onClicked: controller.unloadModel()
                                    Accessible.name: "Descarregar o modelo atual"
                                }
                            }

                            Text {
                                Layout.fillWidth: true
                                text: controller.statusMessage
                                color: theme.textMuted
                                font.family: theme.fontFamily
                                font.pixelSize: 11
                                wrapMode: Text.Wrap
                            }
                        }
                    }

                    Rectangle {
                        Layout.fillWidth: true
                        Layout.preferredHeight: 286
                        radius: theme.radiusMedium
                        color: theme.background
                        border.width: 1
                        border.color: theme.border

                        ColumnLayout {
                            anchors.fill: parent
                            anchors.margins: 14
                            spacing: 12

                            RowLayout {
                                Layout.fillWidth: true
                                Text {
                                    text: "Telemetria"
                                    color: theme.text
                                    font.family: theme.fontFamily
                                    font.pixelSize: 15
                                    font.weight: Font.DemiBold
                                }
                                Item { Layout.fillWidth: true }
                                Text {
                                    text: window.demoMode ? "SIMULADA" : "REAL"
                                    color: window.demoMode ? theme.warning : theme.success
                                    font.family: theme.fontFamily
                                    font.pixelSize: 10
                                    font.weight: Font.Bold
                                }
                            }

                            GridLayout {
                                Layout.fillWidth: true
                                columns: 2
                                columnSpacing: 8
                                rowSpacing: 8

                                MetricTile {
                                    objectName: "ttftMetric"
                                    Layout.fillWidth: true
                                    label: "TTFT"
                                    value: window.metricValue("ttft_ms", "ms")
                                    accent: true
                                }
                                MetricTile {
                                    Layout.fillWidth: true
                                    label: "Decode"
                                    value: window.metricValue("decode_tps", "tok/s")
                                    accent: true
                                }
                                MetricTile {
                                    Layout.fillWidth: true
                                    label: "Prefill"
                                    value: window.metricValue("prefill_tps", "tok/s")
                                }
                                MetricTile {
                                    Layout.fillWidth: true
                                    label: "RAM"
                                    value: window.metricValue("ram_mb", "MB")
                                }
                            }
                        }
                    }

                    Rectangle {
                        Layout.fillWidth: true
                        Layout.preferredHeight: 112
                        radius: theme.radiusMedium
                        color: theme.surfaceRaised
                        border.width: 1
                        border.color: theme.border

                        ColumnLayout {
                            anchors.fill: parent
                            anchors.margins: 14
                            spacing: 7

                            Text {
                                text: "INTEGRAÇÃO"
                                color: theme.gold
                                font.family: theme.fontFamily
                                font.pixelSize: 10
                                font.weight: Font.Bold
                                font.letterSpacing: 1
                            }
                            Text {
                                Layout.fillWidth: true
                                text: window.demoMode
                                      ? "A interface usa um adaptador isolado. A simulação termina quando o runtime LE-004-A for conectado."
                                      : "O runtime LE-004-A está ativo. A sessão é reutilizada entre pedidos e a carga ocorre fora da interface."
                                color: theme.textMuted
                                font.family: theme.fontFamily
                                font.pixelSize: 12
                                wrapMode: Text.Wrap
                            }
                        }
                    }

                    Item { Layout.fillHeight: true }
                }
            }
        }
    }
}
