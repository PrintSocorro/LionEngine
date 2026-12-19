import QtQuick
import QtQuick.Controls

Rectangle {
    id: control

    property string label: ""
    property string tone: "neutral"

    Theme { id: theme }

    implicitWidth: labelLabel.implicitWidth + 20
    implicitHeight: 28
    radius: height / 2
    color: tone === "success"
           ? theme.successSoft
           : tone === "warning"
             ? theme.warningSoft
             : tone === "danger"
               ? theme.dangerSoft
               : theme.surfaceRaised
    border.width: 1
    border.color: tone === "success"
                  ? theme.success
                  : tone === "warning"
                    ? theme.warning
                    : tone === "danger"
                      ? theme.danger
                      : theme.border

    Accessible.name: label

    Text {
        id: labelLabel
        anchors.centerIn: parent
        text: control.label
        color: control.tone === "success"
               ? theme.success
               : control.tone === "warning"
                 ? theme.warning
                 : control.tone === "danger"
                   ? theme.danger
                   : theme.textMuted
        font.family: theme.fontFamily
        font.pixelSize: 12
        font.weight: Font.DemiBold
    }
}
