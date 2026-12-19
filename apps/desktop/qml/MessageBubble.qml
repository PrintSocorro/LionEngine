import QtQuick
import QtQuick.Controls
import QtQuick.Layouts

Rectangle {
    id: control

    property string author: "assistant"
    property string body: ""
    property bool pending: false

    readonly property bool outgoing: author === "user"

    Theme { id: theme }

    implicitHeight: content.implicitHeight + 28
    radius: theme.radiusMedium
    color: outgoing ? theme.goldSoft : theme.surfaceRaised
    border.width: 1
    border.color: outgoing ? theme.gold : theme.border

    Accessible.name: (outgoing ? "Você" : "LionEngine") + ": " + body

    ColumnLayout {
        id: content
        anchors.left: parent.left
        anchors.right: parent.right
        anchors.top: parent.top
        anchors.margins: 14
        spacing: 6

        Text {
            text: control.outgoing ? "VOCÊ" : "LIONENGINE"
            color: control.outgoing ? theme.gold : theme.textMuted
            font.family: theme.fontFamily
            font.pixelSize: 10
            font.weight: Font.Bold
            font.letterSpacing: 0.8
        }

        Text {
            objectName: "messageBodyText"
            Layout.fillWidth: true
            text: control.pending && control.body.length === 0 ? "Gerando resposta..." : control.body
            color: theme.text
            font.family: theme.fontFamily
            font.pixelSize: 14
            wrapMode: Text.Wrap
            textFormat: Text.PlainText
        }
    }
}
