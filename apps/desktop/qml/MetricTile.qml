import QtQuick
import QtQuick.Controls
import QtQuick.Layouts

Rectangle {
    id: control

    property string label: ""
    property string value: "--"
    property bool accent: false

    Theme { id: theme }

    implicitHeight: 78
    radius: theme.radiusMedium
    color: theme.surfaceRaised
    border.width: 1
    border.color: theme.border

    Accessible.name: label + ": " + value

    ColumnLayout {
        anchors.fill: parent
        anchors.margins: 12
        spacing: 5

        Text {
            Layout.fillWidth: true
            text: control.label
            color: theme.textMuted
            font.family: theme.fontFamily
            font.pixelSize: 11
            elide: Text.ElideRight
        }

        Text {
            objectName: "metricValueText"
            Layout.fillWidth: true
            text: control.value
            color: control.accent ? theme.gold : theme.text
            font.family: theme.fontFamily
            font.pixelSize: 16
            font.weight: Font.DemiBold
            wrapMode: Text.Wrap
            maximumLineCount: 2
            elide: Text.ElideRight
        }
    }
}
